#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : logger.py
@Date    : 2023/10/4
"""
import json
import os.path as osp
import sys
import numpy as np

from pathlib import Path
from typing import Dict, List
from omegaconf import OmegaConf

from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration


# Where experiment outputs are saved by default:
DEFAULT_DATA_DIR = osp.abspath(osp.dirname(osp.dirname(osp.dirname(__file__))))

def _supports_color():
    return sys.stdout.isatty()

def setup_logger_dir(configs: List[Dict]):
    # parse the configurations
    args_config, ego_config, cbv_config, cbv_recog_config, collect_data_config = configs
    parts = [
        ego_config['policy_name'],
        cbv_config['policy_name'],
        args_config['exp_name'] if args_config['exp_name'] else None,
        f"seed{args_config['seed']}"
    ]

    full_exp_name = '-'.join(filter(None, parts))

    # logger dir
    logger_dir = Path(DEFAULT_DATA_DIR) / args_config['output_dir'] / args_config['mode'] / full_exp_name

    train_repetitions = args_config['train_repetitions']
    eval_runs = args_config.get('eval_runs', 1)
    eval_runs_affects_naming = args_config['mode'] == 'eval' and eval_runs != 1

    # Keep legacy naming unless eval_runs differs from the default single run.
    route_tag_value = eval_runs if eval_runs_affects_naming else train_repetitions
    route_tag = f"{args_config['route_name']}x{route_tag_value}"
    model_route_name = args_config.get('train_route_name') or args_config['route_name']
    model_route_tag = f"{model_route_name}x{train_repetitions}"

    if args_config['use_ego_pre_ckpt'] and args_config['mode'] == 'eval':
        output_fine_tuner_name = route_tag + "-" + "pretrained"
        model_fine_tuner_name = output_fine_tuner_name
    else:
        # Checkpoint lookup should stay compatible with training-time naming.
        model_fine_tuner_name = model_route_tag + "-" + ego_config['ego_fine_tuner'] + "_finetuner"
        if args_config['mode'] == 'eval' and (model_route_name != args_config['route_name'] or eval_runs_affects_naming):
            output_fine_tuner_name = route_tag + "-" + f"train_{model_route_tag}" + "-" + ego_config['ego_fine_tuner'] + "_finetuner"
        else:
            output_fine_tuner_name = model_fine_tuner_name
    
    ego_model_info = [
        model_fine_tuner_name,
        ego_config['cbv_policy_name'],
        f"seed{args_config['seed']}"  # current seed
    ]
    ego_model_name = '-'.join(filter(None, ego_model_info))

    # add worker name for train ego mode
    if args_config['mode'] == 'train_ego':
        logger_dir = logger_dir / output_fine_tuner_name

    # add worker name for data collection and eval mode
    if args_config['mode'] == 'collect_data' or args_config['mode'] == 'eval':
        worker_name = f"worker_{args_config['worker_id']}"
        logger_dir = logger_dir / output_fine_tuner_name / worker_name
    
    # CBV model name
    if args_config['mode'] == 'train_cbv':
        CBV_model_infos = [
            cbv_config['ego_policy'],
            args_config['exp_name'] if args_config['exp_name'] else None,
            f"seed{args_config['seed']}"  # current seed
        ]
    else:
        CBV_model_infos = [
            cbv_config['pretrain_ego'],  # pretrain ego policy
            args_config['pretrain_exp_name'] if args_config['pretrain_exp_name'] else None,
            f"seed{args_config['pretrain_seed']}"  # pretrained seed
        ]
    CBV_model_name = '-'.join(filter(None, CBV_model_infos))

    return logger_dir, ego_model_name, CBV_model_name


def is_json_serializable(v):
    try:
        json.dumps(v)
        return True
    except:
        return False


def remove_redundancy(base: dict, other: dict) -> dict:
    """
    Remove keys from `other` that are either not in `base` or have the same value in both.
    """
    return {k: v for k, v in other.items() if k not in base or base[k] != v}


def convert_json(obj):
    """ Convert obj to a version which can be serialized with JSON. """
    if is_json_serializable(obj):
        return obj
    else:
        if isinstance(obj, dict):
            return {convert_json(k): convert_json(v) for k, v in obj.items()}
        elif isinstance(obj, tuple):
            return (convert_json(x) for x in obj)
        elif isinstance(obj, list):
            return [convert_json(x) for x in obj]
        elif hasattr(obj, '__name__') and not ('lambda' in obj.__name__):
            return convert_json(obj.__name__)
        elif hasattr(obj, '__dict__') and obj.__dict__:
            obj_dict = {convert_json(k): convert_json(v) for k, v in obj.__dict__.items()}
            return {str(obj): obj_dict}

        return str(obj)


def statistics_scalar(x, with_min_and_max=False):
    """
    Get mean/std and optional min/max of scalar x across MPI processes.
    Args:
        x: An array containing samples of the scalar to produce statistics
            for.
        with_min_and_max (bool): If true, return min and max of x in 
            addition to mean and std.
    """
    x = np.array(x, dtype=np.float32)
    mean = np.mean(x)
    std = np.std(x)  # compute global std
    if with_min_and_max:
        return mean, std, np.min(x), np.max(x)
    return mean, std


color2num = dict(
    gray=30,
    red=31,
    green=32,
    yellow=33,
    blue=34,
    magenta=35,
    cyan=36,
    white=37,
    crimson=38
)


def colorize(string, color, bold=False, highlight=False):
    """
    Colorize a string.

    This function was originally written by John Schulman.
    """
    attr = []
    num = color2num[color]
    if highlight: num += 10
    attr.append(str(num))
    if bold: attr.append('1')
    return '\x1b[%sm%s\x1b[0m' % (';'.join(attr), string)


def colorprint(string, color):
    print(colorize(string, color, bold=True))


class Logger:
    """
        A general-purpose logger.
        Makes it easy to save diagnostics, hyperparameter configurations, the state of a training run, and the trained model.
    """
    def __init__(self, configs: List[Dict]):
        """
            Initialize a Logger.

            Args:
                output_dir (string): A directory for saving results to.
        """
        self.video_render = None
        self.output_dir, self.ego_model_name, self.CBV_model_name = setup_logger_dir(configs)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.color_output = _supports_color()
        self.save_config(configs)
        self.log('>> ' + '-' * 40)
        self.log(">> Logging to %s" % self.output_dir, 'green')
        self.log('>> ' + '-' * 40)

    def save_config(self, configs: Dict):
        """
            Save the configuration to a file.
            Args:
                config (dict): The configuration to save.
        """
        base_config = configs[0]
        ego_config = remove_redundancy(base_config, configs[1])
        cbv_config = remove_redundancy(base_config, configs[2])
        cbv_recog_config = remove_redundancy(base_config, configs[3])
        collect_data_config = remove_redundancy(base_config, configs[4])

        config_dict = {
            "base_config": base_config,
            "ego_config": ego_config,
            "cbv_config": cbv_config,
            "cbv_recog_config": cbv_recog_config,
            "collect_data_config": collect_data_config,
        }
        config_path = self.output_dir / 'config.yaml'
        cfg = OmegaConf.create(config_dict)
        OmegaConf.save(config=cfg, f=config_path)

    def log(self, msg, color='green'):
        # print with color
        if self.color_output:
            print(colorize(msg, color, bold=True))
        else:
            print(msg)

    def log_route_info(self, routes: List[RouteScenarioConfiguration], episode_reward: float):
        file_path = self.output_dir / 'route_info.txt'
        with open(file_path, 'a') as file:
            file.writelines(f"episode: {route.index}, route_id: {route.route_id}, route_data_id: {route.data_id}, town: {route.town}, rep_index: {route.repetition_index}, episode_reward: {round(episode_reward, 2)}\n" for route in routes)
    
    def init_video_render(self, env_params):
        from rift.gym_carla.visualization.video_render import VideoRender
        self.video_render = VideoRender(self.output_dir, env_params, logger=self)
