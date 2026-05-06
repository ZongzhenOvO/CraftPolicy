
## Install

Run the install commands sequentially. Steps 3-5 operate inside `rift/ego/b2d`; run the simulation commands in Step 6 from the repository root.

- **STEP 1: Set environment variables**
    ```bash
    # CUDA 11.7 is used by the root requirements.txt torch/natten wheels.
    # GCC 9.x is recommended for compiling the B2D/MMCV CUDA extensions.
    export PATH=YOUR_GCC_PATH/bin:$PATH
    export CUDA_HOME=YOUR_CUDA_PATH/
    ```
- **STEP 2: Install ninja and packaging**
    ```bash
    pip install ninja packaging
    ```
- **STEP 3: Install the local B2D/MMCV package**
    ```bash
    cd rift/ego/b2d
    pip install -r requirements.txt
    pip install -v -e .
    ```

- **STEP 4: Install the mmdet_plugin/opt for SparseDrive and HiP-AD**
    ```bash
    cd adzoo/sparsedrive/mmdet3d_plugin/ops
    python setup.py develop
    
    cd ../../../hip_ad/mmdet3d_plugin/ops/
    python setup.py develop
    ```

- **STEP 5: Prepare pretrained weights.**
    Create the checkpoint directory used by the ego config files:

    ```bash
    ## Back to b2d folder
    cd ../../../../
    mkdir ckpt
    ```
    **Download Model Ckpt**

    |       Name        |                         Google Drive                         | Approx. Size |         Storage Place         |
    | :---------------: | :----------------------------------------------------------: | :----------: | :---------------------------: |
    |    resnet50 (required)    | [Hugging Face](https://huggingface.co/rethinklab/Bench2DriveZoo/blob/main/r101_dcn_fcos3d_pretrain.pth)/[Baidu Cloud](https://pan.baidu.com/s/1o7owaQ5G66xqq2S0TldwXQ?pwd=1234) |    98 MB    |   [rift/ego/b2d/ckpt](./ckpt)   |
    | UniAD | [Hugging Face](https://huggingface.co/rethinklab/Bench2DriveZoo/blob/main/uniad_base_b2d.pth)/[Baidu Cloud](https://pan.baidu.com/s/11p9IUGqTax1f4W_qsdLCRw?pwd=1234) |    951 MB     | [rift/ego/b2d/ckpt/uniad](./ckpt/uniad) |
    | VAD | [Hugging Face](https://huggingface.co/rethinklab/Bench2DriveZoo/blob/main/vad_b2d_base.pth)/[Baidu Cloud](https://pan.baidu.com/s/1rK7Z_D-JsA7kBJmEUcMMyg?pwd=1234) |    668 MB     | [rift/ego/b2d/ckpt/vad](./ckpt/vad) |
    | SparseDrive (v1&v2) | [Google Drive](https://drive.google.com/drive/folders/1YEamzCBeSru0rpkWWDpSAtylMNvcvWwr?usp=drive_link) |    2.3 G    | [rift/ego/b2d/ckpt/sparsedrive](./ckpt/sparsedrive) |
    | HiP-AD | [Google Drive](https://drive.google.com/drive/folders/1bo6cFcDXoSFDJUG6lIP1lpylmY3_ciKp?usp=drive_link) |    1.1 G    | [rift/ego/b2d/ckpt/hip_ad](./ckpt/hip_ad/) |
    | MindDrive | [Google Drive](https://drive.google.com/drive/folders/1tHaAJXsfLQm2ty5xodZQZlmYYSfzGV-V?usp=drive_link) | 5.6 G | [rift/ego/b2d/ckpt/mind_drive](./ckpt/mind_drive/) |
    
- **STEP 6: Running simulation (E2E agent as AV).**

    Use the following commands to evaluate different E2E agents. Add `--record_video` and `--save_eval_result` to save videos and evaluation artifacts.

    ```bash
    # UniAD as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg uniad.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```

    ```bash
    # VAD as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg vad.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```

    ```bash
    # SparseDrive as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg sparsedrive.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```

    ```bash
    # HiP-AD as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg hip_ad.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```

    ```bash
    # MindDrive as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg mind_drive.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```
    
    ```bash
    # SparseDriveV2 as AV, scenario traffic
    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg sparsedrive_scorer.yaml --cbv_cfg scenario.yaml --mode eval -rep 1 --record_video --save_eval_result
    ```
    
    > `--cbv_cfg` can be `autopilot.yaml`, `scenario.yaml`, `pluto.yaml`, etc.
