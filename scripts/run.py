#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : run.py
@Date    : 2023/10/4
"""
import os
import sys
import socket
import time
import traceback
import os.path as osp
import atexit
import torch
import subprocess
import signal
import carla

from rift.scenario.tools.exception import CollectorStuck, SpawnRuntimeError
from rift.util.run_util import load_config
from rift.util.torch_util import set_seed, set_torch_variable
from rift.carla_runner import CarlaRunner

MODE_TO_ROUTES = {
    'eval': 'rift/scenario/route/bench2drive10.xml',
    # 'eval': 'rift/scenario/route/bench2drive220.xml',
    'train_cbv': 'rift/scenario/route/bench2drive220.xml',
    'collect_data': 'rift/scenario/route/bench2drive220.xml',
}


E2E_CFG = {'sparsedrive.yaml', 'sparsedrive_scorer.yaml', 'uniad.yaml', 'vad.yaml', 'hip_ad.yaml', 'mind_drive.yaml'}


def cleanup(server_pid):
    try:
        os.killpg(os.getpgid(server_pid), signal.SIGKILL)
        print(f">> Successfully sent SIGKILL to process group {server_pid}")
        time.sleep(1)
        os.kill(server_pid, 0)
    except ProcessLookupError:
        print(f">> CARLA server with PID {server_pid} has been successfully terminated.")
    except Exception as e:
        print(f">> Failed to terminate CARLA server with PID {server_pid}: {e}")


def setup_simulation(args, carla_device_id):
    """
    Prepares the simulation by getting the client, and setting up the world and traffic manager settings
    """
    carla_path = os.environ["CARLA_ROOT"]
    args.port = find_free_port(args.base_port + 150 * carla_device_id)

    # the command to start the carla server
    cmd1 = f"{os.path.join(carla_path, 'CarlaUE4.sh')} -nosound -carla-rpc-port={args.port}"
    if not args.render:
        cmd1 += " -nullrhi"
        print(">> Running Carla without GPU!", flush=True)
    else:
        cmd1 += f" -RenderOffScreen -graphicsadapter={carla_device_id}"
    # user the subprocess.Popen to start the server in the background
    server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
    print(">> Starting Carla:", cmd1, flush=True)
    # Register cleanup operations when exiting
    atexit.register(cleanup, server.pid)
    time.sleep(5)
        
    attempts = 0
    num_max_restarts = 2
    start_timeout = 50
    while attempts < num_max_restarts:
        try:
            client = carla.Client(args.host, args.port)
            client.set_timeout(start_timeout)

            settings = carla.WorldSettings(
                synchronous_mode = True,
                fixed_delta_seconds = 1.0 / args.frame_rate,
                deterministic_ragdolls = True,
                spectator_as_ego = False,
                no_rendering_mode = not args.render,  # only render the scene when needed
            )
            client.get_world().apply_settings(settings)
            print(f">> load world success, attempts={attempts}", flush=True)
            break
        except Exception as e:
            print(f">> load world failed , attempts={attempts}", flush=True)
            print(e, flush=True)
            attempts += 1
            time.sleep(2)

    attempts = 0
    num_max_restarts = 2
    traffic_manager = None
    while attempts < num_max_restarts:
        try:
            args.tm_port = find_free_port(args.base_tm_port + 150 * carla_device_id)
            traffic_manager = client.get_trafficmanager(args.tm_port)
            traffic_manager.set_synchronous_mode(True)
            traffic_manager.set_hybrid_physics_mode(True)
            print(f">> traffic_manager port:{args.tm_port} init success, try_time={attempts}", flush=True)
            print('>> ' + '-' * 40, flush=True)
            break
        except Exception as e:
            print(f">> traffic_manager init fail, try_time={attempts}", flush=True)
            print(e, flush=True)
            attempts += 1
            time.sleep(5)

    if traffic_manager is None:
        raise RuntimeError("Failed to initialize traffic manager after multiple attempts.")

    # back to normal timeout setting
    client.set_timeout(args.timeout)
    
    return client, traffic_manager, args


def find_free_port(starting_port):
    port = starting_port
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("localhost", port))
                return port
        except OSError:
            port += 1


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='log')
    parser.add_argument('--exp_name', '-exp', type=str, default='')
    parser.add_argument('--pretrain_exp_name', '-pre_exp', type=str, default='')
    parser.add_argument('--mode', '-m', type=str, default='eval', choices=['train_cbv', 'eval', 'collect_data'])
    # simulation setup
    parser.add_argument('--ROOT_DIR', type=str, default=osp.abspath(osp.dirname(osp.dirname(osp.realpath(__file__)))))
    parser.add_argument('--num_scenario', '-ns', type=int, default=1, help='num of scenarios we run in one episode')
    parser.add_argument('--routes', type=str, default='', help='path to the route xml file')
    parser.add_argument('--route_name', type=str, default='bench2drive220', help='name of the route set')
    parser.add_argument('--train_route_name', type=str, default='', help='optional route set name used to resolve fine-tuned model path during eval')
    parser.add_argument('--train_repetitions', '-rep', type=int, default=1, help='Number of train repetitions per route.')
    parser.add_argument('--eval_runs', type=int, default=1, help='Number of eval runs per route.')
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--pretrain_seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--worker_id', type=int, default=0)
    parser.add_argument('--restart_episode', type=int, default=160, help='Force restart after N episodes (per worker); -1 disables')
    # agent-related
    parser.add_argument('--cbv_recog', '-recog', type=str, default='rule', choices=['rule', 'attention'])
    parser.add_argument('--ego_cfg', type=str, default='expert.yaml')
    parser.add_argument('--pretrain_ego', '-pre_ego', type=str, default='pdm_lite', choices=['pdm_lite', 'plant', 'expert'])
    parser.add_argument('--pretrain_cbv', '-pre_cbv', type=str, default='autopilot', choices=['ppo', 'autopilot', 'frea', 'fppo_rs'])
    parser.add_argument('--use_ego_pre_ckpt', '-pre_ego_ckpt', action='store_true', default=False, help='whether to load the pretrained ego checkpoint')
    parser.add_argument('--use_cbv_pre_ckpt', '-pre_cbv_ckpt', action='store_true', default=False, help='whether to load the pretrained cbv checkpoint')
    parser.add_argument('--cbv_cfg', type=str, default='standard_eval.yaml')
    parser.add_argument('--collect_data_cfg', type=str, default='collect_data.yaml')
    # ego fine tuning related
    parser.add_argument('--ego_fine_tuner', '-eft', type=str, default='ppo', choices=['ppo', 'craft', 'rift', 'reinforce_plus', 'grpo', 'soft_align'])
    # simulation-related
    parser.add_argument('--spectator', '-sp', action='store_true', default=False)
    parser.add_argument('--save_eval_result', '-ser', action='store_true', default=False)
    parser.add_argument('--record_video', action='store_true', default=False)
    parser.add_argument('--no_resume', action='store_false', dest='resume', help='Do not resume execution (default: resume=True)')
    parser.add_argument('--frame_skip', '-fs', type=int, default=1, help='skip of frame in each step')
    parser.add_argument('--host', default='localhost', help='IP of the host server (default: localhost)')
    parser.add_argument('--base_port', type=int, default=30000, help='port to communicate with carla')
    parser.add_argument('--base_tm_port', type=int, default=60000, help='traffic manager port')
    parser.add_argument('--frame_rate', '-fps', type=float, default=10.0)
    parser.add_argument('--timeout', default=300.0, type=float, help='Set the CARLA client timeout value in seconds')
    args, unknown = parser.parse_known_args()

    # only start render when record video or use e2e method
    need_render_for_video = args.record_video
    need_render_for_e2e = args.ego_cfg in E2E_CFG
    args.render = need_render_for_video or need_render_for_e2e

    # set the seed and device
    carla_device_id = set_torch_variable()
    
    # setup the simulation
    client, traffic_manager, args = setup_simulation(args, carla_device_id)

    args_dict = vars(args)
    args_dict['unknown'] = unknown
    
    # get the routes file
    args_dict['routes'] = args.routes if args.routes else MODE_TO_ROUTES[args.mode]
    
    torch.set_num_threads(args.threads)
    set_seed(args.seed)

    err_list = []

    configs = [args_dict]

    # load ego config
    ego_config_path = osp.join(args.ROOT_DIR, 'rift/ego/config', args.ego_cfg)
    ego_config = load_config(ego_config_path)
    ego_config.update(args_dict)
    configs.append(ego_config)

    # load cbv planning config
    cbv_config_path = osp.join(args.ROOT_DIR, 'rift/cbv/planning/config', args.cbv_cfg)
    cbv_config = load_config(cbv_config_path)
    cbv_config.update(args_dict)
    configs.append(cbv_config)

    # load CBV config
    cbv_recog_config_path = osp.join(args.ROOT_DIR, 'rift/cbv/recognition/config', f'{args.cbv_recog}.yaml')
    cbv_recog_config = load_config(cbv_recog_config_path)
    cbv_recog_config.update(args_dict)
    configs.append(cbv_recog_config)

    # load collect data config
    collect_data_config_path = osp.join(args.ROOT_DIR, 'data/config', args.collect_data_cfg)
    collect_data_config = load_config(collect_data_config_path)
    collect_data_config.update(args_dict)
    configs.append(collect_data_config)

    # create the main runner
    runner = CarlaRunner(client, traffic_manager, configs)

    # start running
    try:
        runner.run()
    except (SpawnRuntimeError, RuntimeError, CollectorStuck):
        runner.close()
        print("\n>> An Carla server crash during runner.run():")
        traceback.print_exc()
        err_list.append(traceback.format_exc())
        sys.exit(99)
    except KeyboardInterrupt:
        runner.close()
        runner.world.tick()  # normal exit need to tick the world to ensure that all destroy commands are executed
        print("\n>> KeyboardInterrupt: exiting")
        err_list.append(traceback.format_exc())
        sys.exit(1)
    except Exception as e:
        if "TimeoutException" in str(e):
            runner.close()
            print("\n>> A TimeoutException occurred during runner.run():")
            print("Caught exception", e, flush=True)
            traceback.print_exc()
            err_list.append(traceback.format_exc())
            sys.exit(99)
        else:
            runner.close()
            print("\n>> An error occurred during runner.run():")
            print("Caught exception", e, flush=True)
            traceback.print_exc()
            err_list.append(traceback.format_exc())
            sys.exit(1)
    
    for err in err_list:
        print(err)
    
    sys.exit(0)
