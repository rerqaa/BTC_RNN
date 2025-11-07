import subprocess
import os
import shutil
import config

def train_single_model(model_index):
    print(f"\n{'='*20} Training model {model_index}/{config.NUM_MODELS_TO_TRAIN} {'='*20}")

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'

    process = subprocess.run(
        ['python', 'train.py'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', env=env
    )

    if process.returncode != 0:
        print(f"!!! Error during training for model {model_index}:")
        print(process.stdout)
        print(process.stderr)
        return False
    
    print(f"Model {model_index} trained successfully.")
    try:
        if os.path.exists(config.BEST_MODEL_PATH):
            dest_model_name = f'model_{model_index:04d}.keras'
            dest_model_path = os.path.join(config.MODELS_FOR_BATTLE_DIR, dest_model_name)
            shutil.move(config.BEST_MODEL_PATH, dest_model_path)
            print(f"  -> Model saved to: {dest_model_path}")
        else:
            print(f"  -> WARNING: Model file '{config.BEST_MODEL_PATH}' not found after training.")

        charts_to_move = {
            'loss_history.png': f'loss_history_{model_index:04d}.png',
            'accuracy_history.png': f'accuracy_history_{model_index:04d}.png',
            'confusion_matrix.png': f'confusion_matrix_{model_index:04d}.png'
        }
        for src_name, dest_name in charts_to_move.items():
            src_path = os.path.join(config.TRAINING_CHARTS_DIR, src_name)
            if os.path.exists(src_path):
                dest_path = os.path.join(config.CHARTS_DIR, dest_name)
                shutil.move(src_path, dest_path)
        
        return True
    except Exception as e:
        print(f"!!! Error moving files for model {model_index}: {e}")
        return False

if __name__ == '__main__':
    for directory in [config.MODELS_FOR_BATTLE_DIR, config.CHARTS_DIR]:
        if os.path.exists(directory):
            print(f"Clearing directory '{directory}'...")
            shutil.rmtree(directory)
        os.makedirs(directory, exist_ok=True)

    successful_trains = 0
    for i in range(1, config.NUM_MODELS_TO_TRAIN + 1):
        if train_single_model(i):
            successful_trains += 1

    print(f"\n{'='*20} TRAINING COMPLETE {'='*20}")
    print(f"Successfully trained and saved: {successful_trains}/{config.NUM_MODELS_TO_TRAIN} models.")
    print(f"Models are located in: '{config.MODELS_FOR_BATTLE_DIR}'")
    print(f"Training charts are located in: '{config.CHARTS_DIR}'")
