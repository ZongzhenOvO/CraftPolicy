_base_ = './VAD_base_e2e_b2d.py'

model = dict(pts_bbox_head=dict(fine_tuning=True, plan_temperature=0.8))
