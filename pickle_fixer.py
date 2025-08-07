"""
PUBG Model Pickle File Fixer
=============================

This script helps fix pickle compatibility issues by re-saving all model files
with the current Python environment settings.

Run this script in the same directory as your model folders.
"""

import pickle
import os
import sys
from pathlib import Path


def fix_pickle_file(input_path, output_path=None):
    """
    Fix a pickle file by loading it with various methods and re-saving it
    """
    if output_path is None:
        output_path = input_path

    print(f"🔄 Processing: {input_path}")

    # Try multiple loading methods
    loading_methods = [
        lambda f: pickle.load(f),
        lambda f: pickle.load(f, encoding='latin1'),
        lambda f: pickle.load(f, encoding='bytes'),
        lambda f: pickle.load(f, fix_imports=True),
        lambda f: pickle.load(f, encoding='latin1', fix_imports=True),
    ]

    obj = None
    successful_method = None

    for i, method in enumerate(loading_methods):
        try:
            with open(input_path, 'rb') as f:
                obj = method(f)
                successful_method = i + 1
                print(f"✅ Successfully loaded using method {successful_method}")
                break
        except Exception as e:
            print(f"❌ Method {i + 1} failed: {str(e)[:50]}...")
            continue

    if obj is None:
        print(f"🚨 Failed to load {input_path} with any method!")
        return False

    # Re-save with current environment
    try:
        # Create backup
        backup_path = str(input_path) + '.backup'
        if not os.path.exists(backup_path):
            os.rename(input_path, backup_path)
            print(f"💾 Created backup: {backup_path}")

        # Save with new pickle protocol
        with open(output_path, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"✅ Successfully re-saved: {output_path}")
        return True

    except Exception as e:
        print(f"🚨 Failed to re-save {output_path}: {e}")
        # Restore backup if save failed
        if os.path.exists(backup_path):
            os.rename(backup_path, input_path)
            print(f"🔄 Restored backup")
        return False


def fix_all_pickle_files():
    """
    Fix all pickle files in the PUBG project structure
    """
    print("🎮 PUBG Model Pickle File Fixer")
    print("=" * 40)
    print(f"Python version: {sys.version}")
    print(f"Pickle protocol: {pickle.HIGHEST_PROTOCOL}")
    print()

    # Define all pickle files to fix
    pickle_files = [
        # Solo files
        'PUBG_solo/pubg_solo_xgboost_model.pkl',
        'PUBG_solo/pubg_solo_scaler.pkl',
        'PUBG_solo/feature_names_sol.pkl',

        # Duo files
        'PUBG_duo/pubg_duo_xgboost_model.pkl',
        'PUBG_duo/pubg_duo_scaler.pkl',
        'PUBG_duo/feature_names_duo.pkl',

        # Squad files
        'PUBG_squad/pubg_squad_xgboost_model.pkl',
        'PUBG_squad/pubg_squad_scaler.pkl',
        'PUBG_squad/feature_names_squad.pkl',
    ]

    success_count = 0
    total_count = len(pickle_files)

    for pkl_file in pickle_files:
        if os.path.exists(pkl_file):
            if fix_pickle_file(pkl_file):
                success_count += 1
            print()  # Empty line for readability
        else:
            print(f"⚠️  File not found: {pkl_file}")
            print()

    print("=" * 40)
    print(f"📊 Results: {success_count}/{total_count} files fixed successfully")

    if success_count == total_count:
        print("🎉 All files fixed! You can now run your Streamlit app.")
    else:
        print("⚠️  Some files couldn't be fixed. Check the errors above.")
        print("💡 Try running this script in the correct directory.")


def create_test_models():
    """
    Create dummy models for testing if original files are corrupted
    """
    print("🧪 Creating test models for demo purposes...")

    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier

    # Create dummy models and data
    for mode in ['solo', 'duo', 'squad']:
        folder = f'PUBG_{mode}'
        os.makedirs(folder, exist_ok=True)

        # Create dummy features
        if mode == 'solo':
            features = ['kills', 'damage_dealt', 'longest_kill', 'headshot_kills', 'walk_distance']
        elif mode == 'duo':
            features = ['kills', 'damage_dealt', 'assists', 'revives', 'walk_distance', 'team_kills']
        else:  # squad
            features = ['kills', 'damage_dealt', 'assists', 'revives', 'team_kills', 'headshot_kills']

        # Save feature names
        feature_file = f'{folder}/feature_names_{mode[:3]}.pkl'
        with open(feature_file, 'wb') as f:
            pickle.dump(features, f)
        print(f"✅ Created {feature_file}")

        # Create and save dummy model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        dummy_X = np.random.rand(100, len(features))
        dummy_y = np.random.randint(0, 2, 100)
        model.fit(dummy_X, dummy_y)

        model_file = f'{folder}/pubg_{mode}_xgboost_model.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        print(f"✅ Created {model_file}")

        # Create and save dummy scaler
        scaler = StandardScaler()
        scaler.fit(dummy_X)

        scaler_file = f'{folder}/pubg_{mode}_scaler.pkl'
        with open(scaler_file, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✅ Created {scaler_file}")

    print("🎉 Test models created! Your Streamlit app should now work.")


if __name__ == "__main__":
    print("Choose an option:")
    print("1. Fix existing pickle files")
    print("2. Create test models (if original files are corrupted)")
    print("3. Both")

    choice = input("Enter choice (1/2/3): ").strip()

    if choice in ['1', '3']:
        fix_all_pickle_files()
        print()

    if choice in ['2', '3']:
        create_test_models()

    print("\n🎮 Done! Try running your Streamlit app now.")
    print("Command: streamlit run app.py")