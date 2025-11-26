"""
Setup and verification script for the time series forecasting project.
Checks dependencies, creates directories, and validates installation.
"""

import sys
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 80)
    print(f" {text}")
    print("=" * 80)


def check_python_version():
    """Check if Python version is compatible."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Error: Python 3.8 or higher is required")
        print("   Please upgrade your Python installation")
        return False
    
    print("✓ Python version is compatible")
    return True


def create_directories():
    """Create necessary project directories."""
    print_header("Creating Project Directories")
    
    directories = ['checkpoints', 'plots', 'results', 'data']
    
    for dir_name in directories:
        dir_path = Path(dir_name)
        if not dir_path.exists():
            dir_path.mkdir(parents=True)
            print(f"✓ Created: {dir_name}/")
        else:
            print(f"  Already exists: {dir_name}/")
    
    return True


def check_dependencies():
    """Check if required packages are installed."""
    print_header("Checking Dependencies")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
        ('yfinance', 'yfinance'),
        ('statsmodels', 'Statsmodels'),
        ('optuna', 'Optuna'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
    ]
    
    missing_packages = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"✓ {name} is installed")
        except ImportError:
            print(f"❌ {name} is NOT installed")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("\nInstall missing packages with:")
        print("  pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages are installed")
    return True


def check_gpu_availability():
    """Check if GPU is available."""
    print_header("Checking GPU Availability")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print(f"✓ GPU is available")
            print(f"  Device: {torch.cuda.get_device_name(0)}")
            print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print("\n  Training will use GPU for faster performance")
        else:
            print("⚠ GPU is not available")
            print("  Training will use CPU (slower but functional)")
            print("\n  To use GPU:")
            print("  - Install CUDA toolkit")
            print("  - Install PyTorch with CUDA support")
    except ImportError:
        print("⚠ Cannot check GPU (PyTorch not installed)")
    
    return True


def verify_project_files():
    """Verify that all project files exist."""
    print_header("Verifying Project Files")
    
    required_files = [
        'main.py',
        'data_loader.py',
        'transformer_model.py',
        'baseline_models.py',
        'train.py',
        'hyperparameter_tuning.py',
        'evaluation.py',
        'attention_analysis.py',
        'requirements.txt',
        'README.md'
    ]
    
    missing_files = []
    
    for filename in required_files:
        if Path(filename).exists():
            print(f"✓ {filename}")
        else:
            print(f"❌ {filename} - MISSING")
            missing_files.append(filename)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        print("   Please ensure all project files are present")
        return False
    
    print("\n✓ All project files are present")
    return True


def print_quick_start():
    """Print quick start instructions."""
    print_header("Quick Start Guide")
    
    print("""
To run the project:

1. Quick test (10-15 minutes):
   python main.py --no-tune --epochs 30

2. Full run with tuning (45-60 minutes):
   python main.py

3. View results:
   - Plots: plots/
   - Metrics: results/model_comparison.csv
   - Models: checkpoints/

For detailed usage:
   python main.py --help

Documentation:
   - README.md: Complete documentation
   - PROJECT_SUMMARY.md: Technical details
   - QUICK_START.md: Quick reference guide
    """)


def main():
    """Run all setup checks."""
    print("\n" + "=" * 80)
    print(" TIME SERIES FORECASTING PROJECT - SETUP VERIFICATION")
    print("=" * 80)
    
    checks = [
        ("Python Version", check_python_version),
        ("Project Directories", create_directories),
        ("Dependencies", check_dependencies),
        ("GPU Availability", check_gpu_availability),
        ("Project Files", verify_project_files),
    ]
    
    all_passed = True
    
    for check_name, check_func in checks:
        if not check_func():
            all_passed = False
    
    # Final summary
    print_header("Setup Summary")
    
    if all_passed:
        print("✓ All checks passed!")
        print("✓ Project is ready to run")
        print_quick_start()
    else:
        print("❌ Some checks failed")
        print("   Please resolve the issues above before running the project")
        sys.exit(1)


if __name__ == '__main__':
    main()
