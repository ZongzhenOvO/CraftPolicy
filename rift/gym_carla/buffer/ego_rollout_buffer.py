#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : ego_rollout_buffer.py
@Date    : 2024/09/21
"""
import os
import pickle
import random
import numpy as np
from collections import defaultdict, deque

from rift.gym_carla.buffer.base_buffer import BaseBuffer

def atomic_save(obj, file_path):
    tmp_path = file_path + ".tmp"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, file_path)


class EgoRolloutBuffer(BaseBuffer):
    name = 'EgoRolloutBuffer'

    """
        This buffer designed for rl-based on-policy methods
    """
    def __init__(
            self,
            mode,
            ego_config,
            logger=None):
        super().__init__(mode, logger)

        self.buffer_capacity = ego_config['buffer_capacity']
        self.ego_name = ego_config['policy_name']
        self.cbv_name = ego_config['cbv_policy_name']
        self.seed = ego_config['seed']
        self.ego_fine_tuner = ego_config['ego_fine_tuner']
        self.route_name = ego_config['route_name']
        self.train_repetitions = ego_config['train_repetitions']
        self.data_keys = ego_config['data_keys']
        self.ego_id_set = set()

        self.reset_buffer()

    def reset_buffer(self):
        self.buffer_pos = 0
        self.buffer_full = False

        # Keep all collected transitions until freeze/reset.
        self.buffer_data = {
            key: deque() for key in self.data_keys
        }
        # Temporary buffer to store intermediate data
        self.temp_buffer = {key: defaultdict(list) for key in self.buffer_data}

    def process_data_dict(self, data_dict):
        """
            the processed_data_dict contains continuous ego trajectory data
        """
        # initialize
        processed_data_dict = {key: [] for key in self.buffer_data.keys()}

        scenario_lengths = set(len(data) for key, data in data_dict.items() if key in self.buffer_data.keys())
        assert len(scenario_lengths) == 1, 'all the data in the data dict should have same length'
        scenario_length = scenario_lengths.pop()

        for i in range(scenario_length):
            ego_id = data_dict['ego_id'][i]
            # transfer necessary data from the data_dict to the temp buffer
            for key, value in self.temp_buffer.items():
                value[ego_id].append(data_dict[key][i])

            if data_dict['ego_done'][i]:
                # the trajectory of ego is completed, pop the whole trajectory
                for key, value in processed_data_dict.items():
                    value.extend(self.temp_buffer[key].pop(ego_id))  # pop out specific whole trajectory data

        data_lengths = set(len(data) for data in processed_data_dict.values())
        assert len(data_lengths) == 1, 'the data in the processed data dict should have same length'
        data_length = data_lengths.pop()

        return processed_data_dict, data_length

    def store(self, data_dict):
        processed_data_dict, data_length = self.process_data_dict(data_dict)
        if data_length > 5:  # ignore too short ego trajectory
            # Always keep complete trajectory to avoid truncating rollout tails.
            for key, data in self.buffer_data.items():
                data.extend(processed_data_dict[key])
            self.buffer_pos += data_length

            if self.buffer_pos >= self.buffer_capacity:
                self.buffer_full = True

    def get_all_np_data(self):
        '''
        the np array data for traditional rl-based on-policy methods
        '''
        assert self.buffer_full, 'only get the data when the buffer is full'
        data_length = self.buffer_pos
        batch_dict = {}
        for key, deque_data in self.buffer_data.items():
            batch_dict[key] = np.stack([np.array(item) for item in deque_data]).reshape(data_length, -1)

        return batch_dict

    def add_extra_data(self, data_dict: dict):
        """
        Add data to the buffer
        """
        assert self.buffer_full, 'only add data when the buffer is full'
        assert all(len(v) == self.buffer_pos for v in data_dict.values())
        # update the buffer data
        self.buffer_data.update(data_dict)
    
    def get_key_data(self, key: str):
        """
        Get the data from the buffer
        """
        return self.buffer_data[key]
    
    def sample(self, idx):
        '''
        sample the data from the buffer
        '''
        assert self.buffer_full, 'only sample the data when the buffer is full'
        data_length = self.buffer_pos

        # deterministic fetch when an index (or indices) is provided
        indices = idx if isinstance(idx, (list, tuple)) else [idx]
        assert all(0 <= i < data_length for i in indices)

        sampled_data = {
            key: [deque_data[i] for i in indices] if len(indices) > 1 else deque_data[indices[0]]
            for key, deque_data in self.buffer_data.items()
        }
        return sampled_data

    def save_snapshot_to_disk(self, worker_id: str, snapshot_id: str, data_path: str = './snapshots') -> str:
        # Keep stored capacity >= stored length for compatibility with legacy restore helpers.
        stored_capacity = max(self.buffer_capacity, self.buffer_pos)
        payload = {
            'buffer_capacity': stored_capacity,
            'trigger_capacity': self.buffer_capacity,
            'buffer_pos': self.buffer_pos,
            'buffer_full': self.buffer_full,
            'data': {key: list(data) for key, data in self.buffer_data.items()},
        }

        file_path = os.path.join(
            self.get_snapshot_dir(data_path),
            f"rollout_worker_{worker_id}_snapshot_{snapshot_id}.pkl"
        )
        # atomic save
        atomic_save(payload, file_path)

        return file_path

    def get_snapshot_dir(self, data_path: str) -> str:
        return os.path.join(
            data_path,
            f"{self.ego_name}-{self.cbv_name}-seed{self.seed}",
            f"{self.route_name}x{self.train_repetitions}-{self.ego_fine_tuner}_finetuner",
        )

    def freeze(self, worker_id, snapshot_id: str, data_path) -> str:
        self.buffer_full = True  # Mark buffer as full to prevent further modifications.
        return self.save_snapshot_to_disk(worker_id, snapshot_id, data_path)

    @classmethod
    def merge_files(cls, file_paths, ego_config, logger=None):
        """
        Merge multiple snapshot files into a single EgoRolloutBuffer.
        """
        merged_data = defaultdict(list)
        total_len = 0

        for fp in file_paths:
            try:
                # extract data from each file and merge data
                frozen_buffer = FrozenEgoRolloutBuffer.from_disk(fp)
                for key, data in frozen_buffer.buffer_data.items():
                    merged_data[key].extend(data)
                total_len += len(frozen_buffer)
            except Exception as e:
                if logger:
                    logger.log(f"Error loading {fp}: {e}", color='red')
                else:
                    print(f"Error loading {fp}: {e}")

        # Create a new config with updated capacity
        merged_config = ego_config.copy()
        merged_config['buffer_capacity'] = total_len
        
        # Initialize new EgoRolloutBuffer
        buffer = cls(
            mode='train_ego',
            ego_config=merged_config,
            logger=logger
        )
        
        # Populate buffer
        buffer.buffer_data = {
            key: deque(data) for key, data in merged_data.items()
        }
        buffer.buffer_pos = total_len
        buffer.buffer_full = True
        
        return buffer

class FrozenEgoRolloutBuffer:
    def __init__(self, buffer_capacity, buffer_pos, buffer_full, data):
        # Keep capacity consistent with actual stored length.
        self.buffer_capacity = max(buffer_capacity, buffer_pos)
        self.buffer_pos = buffer_pos
        self.buffer_full = buffer_full
        self.buffer_data = data

    def __len__(self):
        return self.buffer_pos

    def get_key_data(self, key: str):
        return self.buffer_data[key]

    def sample(self, batch_size=1):
        assert self.buffer_full, 'only sample the data when the buffer is full'
        data_length = self.buffer_pos
        assert batch_size <= data_length, 'the batch size should be less than the buffer length'
        if batch_size == 1:
            sample_index = random.randint(0, data_length - 1)
            sampled_data = {key: data[sample_index] for key, data in self.buffer_data.items()}
        else:
            sample_indices = random.sample(range(data_length), batch_size)
            sampled_data = {key: [data[idx] for idx in sample_indices] for key, data in self.buffer_data.items()}
        
        return sampled_data

    def to_payload(self):
        return {
            'buffer_capacity': self.buffer_capacity,
            'buffer_pos': self.buffer_pos,
            'buffer_full': self.buffer_full,
            'data': self.buffer_data,
        }

    @classmethod
    def from_payload(cls, payload):
        buffer_pos = payload['buffer_pos']
        buffer_capacity = max(payload['buffer_capacity'], buffer_pos)
        return cls(
            buffer_capacity=buffer_capacity,
            buffer_pos=buffer_pos,
            buffer_full=payload.get('buffer_full', True),
            data={key: list(value) for key, value in payload['data'].items()},
        )

    @classmethod
    def from_disk(cls, filepath: str):
        with open(filepath, "rb") as f:
            payload = pickle.load(f)
        return cls.from_payload(payload)


if __name__ == "__main__":
    
    file_path = "data/rollout_data/sparsedrive_standard/rollout_worker_0_snapshot_1.pkl"

    def test_frozen_buffer_loading(file_path):
        frozen_buffer = FrozenEgoRolloutBuffer.from_disk(file_path)
        
        print(f"Buffer loaded from {file_path}")
        print(f"Buffer capacity: {len(frozen_buffer)}")
        
        if 'action' in frozen_buffer.buffer_data:
            actions = frozen_buffer.get_key_data('action')
            print(f"Loaded 'action' data: {actions[:5].shape}")

        sample_batch = frozen_buffer.sample(batch_size=5)
        print(f"Sampled data (batch_size=5)")

    test_frozen_buffer_loading(file_path)
