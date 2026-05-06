#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : ego_done.py
@Date    : 2024/10/13
'''


class EgoDone():
    def __init__(self, scenario_manager, logger):
        self.scenario_manager = scenario_manager
        self.logger = logger
        self.ego_vehicle = None
        self.ego_terminated = False
        self.ego_truncated = False

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle
        self.ego_terminated = False
        self.ego_truncated = False

    def terminated(self) -> bool:
        """
        get the ego terminated
        """
        ego_collide = self.scenario_manager.ego_status['collide']
        ego_route_deviation = self.scenario_manager.ego_status['route_deviation']

        # terminate condition
        self.ego_terminated = ego_collide or ego_route_deviation

        return self.ego_terminated
        
    def truncated(self) -> bool:
        """
        get the ego truncated
        """
        ego_blocked = self.scenario_manager.ego_status['blocked']
        # truncate condition
        self.ego_truncated = ego_blocked
        return self.ego_truncated       
    
    def done(self) -> bool:
        """
        get the ego done
        """
        # depends on the scenario manager running status
        return not self.scenario_manager.running