# Geometry-aware flow models

Code for the DF-PINN, BC-PINN, single-geometry adaptation, full-dataset fine-tuning, and CFD-supervised models. Training equations, optimizer implementations and sampling operations are taken from the corresponding experiments.

## Quick start with the companion data archive

Extract both archives into one parent directory. Run the commands from `GA_PINN_3D/`, with `../article-data/` alongside it. The data archive supplies STL files, six ready-to-use geometry caches, CFD fields and the released weights. Use Python 3.11 or 3.12. Install the matching CUDA build of PyTorch 2.10.0 for GPU training.

```sh
python -m pip install -r requirements.txt
python verify_data.py ../article-data
```

Predict the forward flow for one training geometry at the coordinates of the CFD cells. Both commands read only the coordinates from the file supplied via `--points`. Use `--device cpu` for inference without a GPU. Outputs are NPZ files with `xyz_m`, `velocity_m_s` and `pressure_pa`.

```sh
python predict.py --weights ../article-data/weights/DF149200/model_snapshot.pth --dataset ../article-data/dataset/stl --cache ../article-data/cache --case 0096_A_AO_COA/1_1.stl --points ../article-data/cfd/train/0096_A_AO_COA/1_1_forward.npz --out runs/df.npz
python supervised/predict.py --data ../article-data/supervised --weights ../article-data/weights/CFD_SUPERVISED_FULL121/best_3000_weights.pt --case 0096_A_AO_COA/1_1.stl --points ../article-data/cfd/train/0096_A_AO_COA/1_1_forward.npz --out runs/supervised.npz
```

For BC-PINN and fine-tuning, replace the DF weights with `weights/BC150000/model_snapshot.pth` or `weights/FT42000/model_snapshot.pth` under the same data root. For the adapted model use the following command.

```sh
python predict.py --weights ../article-data/weights/SINGLE149200/model_snapshot.pth --fixed-cls ../article-data/weights/SINGLE149200/fixed_cls.pt --dataset ../article-data/dataset/stl --cache ../article-data/cache --case 0096_A_AO_COA/1_1.stl --direction forward --points ../article-data/cfd/train/0096_A_AO_COA/1_1_forward.npz --out runs/adapted.npz
```

The packaged geometry caches were regenerated from the STL files. Random surface sampling changes the estimated cap centers. For the adapted case only, the code checks the STL digest, direction and agreement of the sampled centers, then uses the centers saved with the fixed CLS. Other predictions use the supplied geometry cache as generated. For direct comparison of fields use a common coordinate array and direction. The supplied weight files are trusted PyTorch artifacts. Verify their hashes before loading.

## Installation and data

Python 3.11+ and a CUDA-enabled PyTorch installation are required for PINN training. Verify that the installed PyTorch build can access the GPU before training.

Use the accompanying STL dataset as `../article-data/dataset/stl`, pointing to its `stl` directory. Each segment has four files: the complete surface, two caps, and the wall. The six small-set training geometries are listed in `data/train.json`. No CFD labels enter PINN training.

Six caches are supplied. To regenerate them from scratch, point --cache to a new empty directory. To reuse existing entries and build missing ones, run the following.

```sh
python build_cache.py --dataset ../article-data/dataset/stl --cache ../article-data/cache
```

For fine-tuning, generate the historical full training set:

```sh
python build_cache.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --cases data/ft_split.json --split train
```

The fine-tuning experiment used 122 accepted segments (101/10/11 train/validation/test). Its split is retained in `data/ft_split.json`. The subsequent 121-segment supervised dataset excludes `0098_A_AO_COA/1_2.stl`; that STL is still available in the full-max dataset. Do not silently substitute the revised selection when reproducing fine-tuning.

## DF-PINN

```sh
python train_hard.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --out runs/hard
```

The training chain ends at 149,200 epochs. Phase A lasts 9,200 epochs. Phase B freezes the encoder, initializes an independent pressure head by copying the flow head, and introduces a bounded pressure gain. The phase-B objective uses momentum, divergence, boundary phi penalties, inlet/outlet flow balance, and wall-normal flux. Augmented-Lagrangian adaptation starts at 49,200; gradient balancing is added at 59,200; the wall-normal flux term is removed at 79,200. The pressure head has three times the flow-head LR. Cosine cycles last 10,000 epochs, with the established reduction of the base scale by 0.05 per cycle.

## BC-PINN

```sh
python train_soft.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --out runs/soft
```

The encoder remains trainable and there is no phi head. For the first 15,000 epochs, momentum and divergence weights increase smoothly while wall, inlet and flow-balance constraints remain active. At 15,000, the main objective adds wall-normal flux, calibrated once to 5% of the shared-parameter PDE gradient norm, and uses augmented-Lagrangian adaptation plus gradient balancing. Momentum/divergence RAD and boundary RAD are enabled in this main stage.

The selected model includes the following later sampling changes: from 75,000 to 90,000, PDE RAD is disabled and every second PDE point is retained. From 90,000, all PDE points are used, but their optimization contributions are active every second optimizer step; the interval becomes 3 at 104,500, 4 at 120,000, 6 at 120,500, and 10 at 135,000. Boundary and flow terms remain active every step. Training ends at 150,000. These gates use the optimizer-step clock, shared by both accumulated microbatches. Real PDE values remain available to adaptive weighting even on steps where their optimization contribution is inactive.

## Single-geometry adaptation

Save a full DF-PINN checkpoint at 139,200 (`--epochs 139200`), then run:

```sh
python train_adaptation.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --source checkpoint_139200.pt --out runs/adaptation
```

Only `0096_A_AO_COA/1_1.stl`, forward direction, is sampled. The encoder is frozen, geometric augmentation is disabled, and one CLS is fixed for all samples and all heads. The wall-normal flux term is restored; existing optimizer and five-term adaptive states are retained. The final epoch is 149,200. The fixed CLS and its reference batch are saved alongside the checkpoint.

To reproduce the adaptation from the supplied source and original token, run the following from the code root.

```sh
python import_source.py --source ../article-data/weights/SINGLE_SOURCE139200/resume_state.zip --out source139200.pt
python train_adaptation.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --source source139200.pt --fixed-cls ../article-data/weights/SINGLE149200/fixed_cls.pt --reference-batch ../article-data/weights/SINGLE149200/fixed_cls_reference_batch.pt --out runs/adaptation
```

## Full-dataset fine-tuning

```sh
python train_ft.py --dataset ../article-data/dataset/stl --cache ../article-data/cache --initial-model ../article-data/weights/FT42000/initial_model.pth --out runs/ft
```

The required initial model is the pretrained 39,949-epoch HARD snapshot, SHA-256 `19804495503e19b96984e2eeb09f898ff591e2063707e7a403787066b0f31ef4`. Fine-tuning has its own epoch clock. It starts with batch 15; at 2,000, batch 32 and a fresh SOAP optimizer are introduced, with a 200-epoch warm-up. Phase B starts at 12,000. Augmented-Lagrangian adaptation and gradient balancing begin at 14,000; wall-normal flux is removed at 32,000. The selected final epoch is 42,000. RAD scores and selected-point backward passes retain the original chunked implementation.

## CFD-supervised model

CFD fields are distributed separately as `manifest.json` plus `cases/*.npz`. The expected directed cases and checksums are listed in `supervised/cases.json`. The manifest must contain all 242 directions: 200 train, 20 validation, 22 test. This is a separate model trained from scratch, without phi or PDE losses.

```sh
python supervised/train.py --data ../article-data/supervised --out runs/supervised
```

SOAP updates all model parameters. An epoch is one pass over all training directions. The initial base LR is 1e-3; after 14,000 epochs, cosine cycles use base LR 1e-4, period 10,000, peak factor 1.5, minimum factor 0.2 and a 200-epoch warm-up. Training has a 24,000-epoch budget. Model selection uses validation only. Rotation, reflection and axis permutation transform both geometry and velocity targets. Pressure retains the signed outlet-distance factor and physical scale `140 * Vin`.

Optional `--train6 ../article-data/train6` adds the original six-geometry diagnostic metrics. This input is independent of model selection. Test evaluation is an explicit separate command:

```sh
python supervised/train.py --data ../article-data/supervised --test-checkpoint ../article-data/weights/CFD_SUPERVISED_FULL121/best_3000_weights.pt --out runs/supervised_test
```

## Resume and inference

The validation-selected supervised model is the epoch 3000 checkpoint. The last epoch was 24000. The supervised prediction command accepts a geometry and direction from the prepared dataset.

The PINN scripts write complete `checkpoint_*.pt` files, final weights, and local JSON logs. Use the same script with `--resume CHECKPOINT` to continue. Checkpoints include optimizer, scheduler, adaptive weights and random-generator states; weight-only files cannot resume training exactly. Checkpoints written by these scripts have a portable format; historical service archives are separate artifacts.

For HARD, SOFT, FT and adaptation:

```sh
python predict.py --weights model_final.pth --dataset ../article-data/dataset/stl --cache ../article-data/cache --case 0096_A_AO_COA/1_1.stl --points points.npz --out fields.npz
```

`points.npz` contains `xyz_m` in metres. Output velocity is in m/s and pressure in Pa. Add `--fixed-cls fixed_cls.pt` for adaptation weight-only files; the full adaptation checkpoint includes it. `--direction reverse` swaps the two caps.

Stochastic reruns and regenerated point samples can differ from the original training trajectory.
