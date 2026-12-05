# Keras-version

## CS436 Experiment 1: number of preliminary runs

Compare `T=5,10,15` on SST-2 `bal/0` with `n_base=1`, batch size 16,
an epoch cap of 50, and the full unlabeled stopping set. Evaluate on the same
full test set in every run. `T=5` is the controlled baseline. The prior baseline
without full seeding is preliminary evidence and should not be pooled with these runs.

In Colab, first pull the updated repository, install the dependencies **before
importing them**, enable legacy Keras, save BERT to `./params/bert_tf/`, and run
`setup_experiments.py`. Run the following from `/content/BUS-stop/bus-stop-keras`.

```python
# Preview the three commands without using the GPU or creating files.
!python run_experiment1.py --seeds 0 --dry-run

# Optional short integration check. These results are NOT report measurements.
!python run_experiment1.py --seeds 0 --T 5 --epochs 2 --output-dir results/smoke

# First complete comparison: five, ten, and fifteen preliminary models.
!python run_experiment1.py --seeds 0 --output-dir results/experiment1_seed0
```

The runner starts each configuration in a new Python process, sets legacy Keras
and `PYTHONHASHSEED`, and uses unique log prefixes. It stops on a failed run and
keeps already completed results. Output directories must be new; if interrupted,
run only the missing `--T` values in a new directory. Download the results and
logs before Colab discards the runtime. They are ignored by git, not backed up
automatically. No GitHub push or notebook modification is performed by the runner.

If GPU time permits, repeat with `--seeds 1` and `--seeds 2`, using output
directories `results/experiment1_seed1` and `results/experiment1_seed2`.
Nine full experiments train 99 models in total, including the main-stage models.
Use the same T4 runtime/environment and unchanged dataset/checkpoint files for
all comparisons; recorded environment metadata helps detect mismatches.

```python
# Combine repetitions; this does not load TensorFlow or train anything.
!python run_experiment1.py --summarize results/experiment1_seed0 results/experiment1_seed1 results/experiment1_seed2 > results/experiment1_summary.csv
```

Each completed experiment saves a JSON file with configuration, dataset counts,
Python/TensorFlow/Transformers versions, GPU name, selected epoch, last training
epoch, unrounded test accuracy/loss, and runtime. Each completed batch also saves
`summary.csv`. Summary standard deviations use the sample formula (`n-1`);
they are blank for one observation. Duplicate `(T, seed)` results and mixed
configurations/environments are rejected. Unequal seed sets produce a warning.
The summarizer accepts multiple directories, including partial batches.

Timing uses a monotonic wall clock. Preliminary time includes encoder construction,
preliminary training, predictions, and calibration. Main time includes recreating
the encoder, main training, per-epoch evaluations/predictions, and final test
evaluation. Total time includes preprocessing and both stages, but excludes
Python imports, dependency installation, initial BERT download, split generation,
and writing the final JSON. These are experiment runtimes, not inference-only times.

`--seed` now seeds Python, NumPy, and TensorFlow through Keras. Before the main
stage, the code clears Keras state, resets the same seed, and recreates the encoder
from the saved checkpoint. This prevents the preliminary stage's random-state
consumption from depending on `T` and carrying into the main stage. GPU operations
may still be nondeterministic; bit-for-bit reproducibility is not guaranteed.
The existing confidence sorting and stopping rules are preserved.

Interpret lower selected-epoch standard deviation as more consistent stopping,
not automatically better accuracy. Report accuracy mean/standard deviation and
mean total runtime alongside it. Three seeds provide limited evidence. The
original split algorithm uses `labeled_count // T` as its stride, so changing
`T` changes split placement as well as model count; the conditions are not nested
extensions of the same first five preliminary splits. Hypothesis 2 subsampling
is not implemented in this change.

## Original implementation instructions

First, you need to download pre-trained parameters (See 'download_params.py').  
Below is an example code for BERT-base.  
````
# For the tensorflow version, 
# Refer to "https://github.com/google-research/bert" to download the pretrained parameters

# For the keras version,
# You can download pre-trained parameters as below.
# The file name must be "pytorch_model.bin".

import requests
URL = "https://cdn.huggingface.co/bert-base-uncased-pytorch_model.bin"
response = requests.get(URL)
open("./params/bert_base/pytorch_model.bin","wb").write(response.content)
````

We used Anaconda, and follows the below commands to implement the virtual enviroment.
````
conda create --name env_name python=3.6
conda activate env_name 
conda install -c anaconda tensorflow-gpu=2.2.0
conda install -c conda-forge transformers=3.3.1
conda install -c anaconda scikit-learn
conda install -c conda-forge dataclasses=0.7
conda install -c conda-forge sentencepiece=0.1.91
````

"setup_experiments.py" can generate five sample sets for each balanced and imbalanced setting (K=50) of SST-2 dataset. (Refer to the paper for detail about the experiments)  
````
python setup_experiments.py
````

After that, you can experiments with these settings.  
For example, if you want to use gpu0 and experiment with the balanced classification, then the command is as below. 
````
for t in {0..4}; do CUDA_VISIBLE_DEVICES=0 python main.py --task SST-2 --data_path bal/$t --seed $t --log_prefix bal_ --word_freeze True; done
````

If you want to use mult-gpu (0 and 1) and experiment with the imbalanced classification, then the command is as below.
````
for t in {0..4}; do CUDA_VISIBLE_DEVICES=0,1 python main.py --task SST-2 --data_path imbal/$t --seed $t --log_prefix imbal_ --word_freeze True; done
````

※ Experimental results can be found in 'logs' folder.
