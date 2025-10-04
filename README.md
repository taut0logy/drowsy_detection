# Drowsy Driver Detection System

## Run Instructions

1. Clone the repository:

    ```bash
    git clone https://github.com/taut0logy/drowsy_detection.git
    ```

2. Install the required dependencies:

    ```bash
    pip install -r requirements.txt
    ```

3. Prepare the dataset:

    - Place your dataset in the `data` directory.
    - Ensure the directory structure is as follows (if not split):

    ```bash
    data/
      └── MRL_raw/
          ├── open/
          └── closed/
    ```

    - Or, if you have a dataset that is already split into training and validation sets, you can place it in the following structure:

    ```bash
    data/
      └── MRL/
          ├── train/
          │    ├── open/
          │    └── closed/
          └── val/
               ├── open/
               └── closed/
    ```

4. (Optional) Split the dataset into training and validation sets if not already done.

    ```bash
    python split_dataset.py
    ```

5. Train the model:

    ```bash
    python train_vit.py --data_dir ./data/MRL --output_dir ./outputs/vit_run --batch_size 32 --epochs 30
    ```

6. Run real-time inference (using CPU):

    ```bash
    python realtime_infer.py --model_path ./outputs/vit_run/best_model.pt --cascade_dir ./haarcascades --device cpu
    ```

7. Run real-time inference (using GPU):

    ```bash
    python realtime_infer.py --model_path ./outputs/vit_run/best_model.pt --cascade_dir ./haarcascades --device cuda
    ```
