# Camera-only Occ3D occupancy eval config (OccuDeploy export for upstream BEVDet).
# Intended path in BEVDet: configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py
# _base_ assumes that BEVDet-relative location.

# Camera-only smoke/eval config: drop LoadPointsFromFile (no trainval LiDAR blobs).
# Inference uses images only; occupancy GT is scored in NuScenesDatasetOccpancy.evaluate().

_base_ = ['./bevdet-occ-r50-4d-stereo-24e_384704.py']

class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

data_config = {
    'cams': [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    'Ncams': 6,
    'input_size': (384, 704),
    'src_size': (900, 1600),
    'resize': (-0.06, 0.11),
    'rot': (-5.4, 5.4),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

bda_aug_conf = dict(
    rot_lim=(-0., 0.),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)

test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, sequential=True),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=False),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['img_inputs'])
        ])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline),
)
