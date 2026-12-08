# Fine-tune a Burmese voice on your PC (NVIDIA GPU)

This starts from Meta's MMS Burmese voice (`facebook/mms-tts-mya`). That model
already speaks Burmese, so it only has to learn *your* voice. The training
code is [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits), whose
recipe works with 80–150 clips; you have 93 (15.5 minutes).

**Licence:** MMS weights are CC BY-NC 4.0, so the fine-tuned voice is
**non-commercial only**.

## What you need

- Windows with an NVIDIA GPU and a current driver (`nvidia-smi` works in a terminal)
- [Python 3.11](https://www.python.org/downloads/) (tick "py launcher" in the installer)
- [Git for Windows](https://git-scm.com/download/win) (it also provides `perl`)
- About 10 GB free on D:

## 1. Get the code and your recordings in place

```powershell
cd "D:\ai workflow"
git clone -b claude/pensive-edison-xgfh47 https://github.com/kan216/burmesespeech.git
cd burmesespeech
mkdir data\raw
```

Copy your three recordings into `D:\ai workflow\burmesespeech\data\raw\` with
**exactly** these names (the clip times in `data\dataset\segments.csv` refer to them):

| File you sent | Save as |
| --- | --- |
| `no_phone_era.wav` (57 s) | `no_phone_era.wav` |
| the 36 s Shwedagon recording | `shwedagon.wav` |
| the 16 min Shwedagon recording | `shwedagon_full.wav` |

## 2. Setup (once, ~15 min, downloads 3–4 GB)

```powershell
powershell -ExecutionPolicy Bypass -File finetune\setup_windows.ps1
```

It creates `D:\ai workflow\mms_venv`, installs PyTorch for your GPU, downloads
the training code and the MMS Burmese checkpoint into `D:\ai workflow\mms_mya_base`.

## 3. Train (~20–60 min)

```powershell
powershell -ExecutionPolicy Bypass -File finetune\train.ps1
```

It cuts your recordings into 16 kHz clips (`D:\ai workflow\mms_mya_dataset`),
checks that the model knows the Burmese characters in your text, and trains.
The result goes to `D:\ai workflow\mms_mya_finetuned`.

Watch progress and listen to samples during training:

```powershell
& "D:\ai workflow\mms_venv\Scripts\tensorboard.exe" --logdir "D:\ai workflow\mms_mya_finetuned"
```

then open http://localhost:6006 (the **Audio** tab has samples).

## 4. Speak

Save Burmese text in a UTF-8 file, for example `hello.txt` (Notepad: *Save as →
Encoding UTF-8*), then:

```powershell
powershell -ExecutionPolicy Bypass -File finetune\speak.ps1 -TextFile hello.txt -OutFile hello.wav
```

Compare with the original MMS voice:

```powershell
powershell -ExecutionPolicy Bypass -File finetune\speak.ps1 -TextFile hello.txt -OutFile before.wav -Model "D:\ai workflow\mms_mya_base"
```

## If something goes wrong

| Message | Fix |
| --- | --- |
| `CUDA out of memory` | In `finetune\finetune_mms_mya.json` set `per_device_train_batch_size` and `per_device_eval_batch_size` to `4`, run `train.ps1` again |
| `CUDA not available` | Update the NVIDIA driver, run `setup_windows.ps1` again |
| `missing recording ...data\raw\...wav` | File name in `data\raw` doesn't match the table above |
| `WARNING: more than 5% of the text would be dropped` | Stop and send me the output: the model's alphabet doesn't cover your text |
| `py` is not recognised | Reinstall Python 3.11 with the "py launcher" option |

Anything else: copy the last ~30 lines of the window and send them to me.

## Notes

- Numbers written as digits (`၁၉၉၆`, `2024`) are left out of training: the
  model's alphabet has no digits. Write numbers out in words when you speak.
- The clip boundaries were found automatically. Clips with wrong boundaries
  teach wrong words: listen through `data\dataset\review.html` after running
  `python -m burmese_tts.segment` (see the main README) if results sound off.
- `monotonic_align_numba.py` replaces the training code's Cython module, so no
  C++ compiler is needed. It gives the same alignment.
