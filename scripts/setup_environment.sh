#!/bin/bash
# Setup script for Medical NER Pipeline

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}$1${NC}"
}

# Default values
PYTHON_VERSION="3.8"
VIRTUAL_ENV_NAME="venv"
INSTALL_CUDA=false
SKIP_VENV=false

# Function to show usage
show_usage() {
    echo "Medical NER Pipeline Setup"
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --python-version VERSION    Python version to use (default: 3.8)"
    echo "  --venv-name NAME            Virtual environment name (default: venv)"
    echo "  --cuda                      Install CUDA version of PyTorch"
    echo "  --skip-venv                 Skip virtual environment creation"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                          # Basic setup with CPU PyTorch"
    echo "  $0 --cuda                   # Setup with CUDA support"
    echo "  $0 --python-version 3.9     # Use Python 3.9"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --python-version)
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --venv-name)
            VIRTUAL_ENV_NAME="$2"
            shift 2
            ;;
        --cuda)
            INSTALL_CUDA=true
            shift
            ;;
        --skip-venv)
            SKIP_VENV=true
            shift
            ;;
        -h|--help)
            show_usage
            ;;
        *)
            echo "Unknown option: $1"
            show_usage
            ;;
    esac
done

print_header "================================================="
print_header "Medical NER Pipeline Environment Setup"
print_header "================================================="

# Check if we're in the right directory
if [ ! -f "requirements.txt" ] || [ ! -f "configs/config.yaml" ]; then
    print_error "This doesn't appear to be the Medical NER project root directory"
    print_error "Make sure you're in the directory containing requirements.txt and configs/"
    exit 1
fi

# Check Python version
print_status "Checking Python installation..."
if command -v python${PYTHON_VERSION} &> /dev/null; then
    PYTHON_CMD="python${PYTHON_VERSION}"
    print_status "Found Python ${PYTHON_VERSION}: $(which python${PYTHON_VERSION})"
elif command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    ACTUAL_VERSION=$(python3 --version | cut -d' ' -f2)
    print_warning "Python ${PYTHON_VERSION} not found, using python3 (${ACTUAL_VERSION})"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    ACTUAL_VERSION=$(python --version | cut -d' ' -f2)
    print_warning "Using system python (${ACTUAL_VERSION})"
else
    print_error "Python not found. Please install Python ${PYTHON_VERSION} or higher"
    exit 1
fi

# Check Python version compatibility
PYTHON_VERSION_CHECK=$($PYTHON_CMD -c "import sys; print(sys.version_info >= (3, 8))")
if [ "$PYTHON_VERSION_CHECK" != "True" ]; then
    print_error "Python 3.8 or higher is required for this project"
    exit 1
fi

# Create virtual environment
if [ "$SKIP_VENV" = false ]; then
    print_status "Setting up virtual environment: ${VIRTUAL_ENV_NAME}"
    
    if [ -d "$VIRTUAL_ENV_NAME" ]; then
        print_warning "Virtual environment already exists"
        read -p "Remove existing virtual environment and recreate? [y/N]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf "$VIRTUAL_ENV_NAME"
            print_status "Removed existing virtual environment"
        else
            print_status "Using existing virtual environment"
        fi
    fi
    
    if [ ! -d "$VIRTUAL_ENV_NAME" ]; then
        $PYTHON_CMD -m venv "$VIRTUAL_ENV_NAME"
        print_status "Created virtual environment: ${VIRTUAL_ENV_NAME}"
    fi
    
    # Activate virtual environment
    source "${VIRTUAL_ENV_NAME}/bin/activate"
    print_status "Activated virtual environment"
    
    # Upgrade pip
    print_status "Upgrading pip..."
    pip install --upgrade pip
else
    print_status "Skipping virtual environment creation"
fi

# Install requirements
print_status "Installing Python dependencies..."

if [ "$INSTALL_CUDA" = true ]; then
    print_status "Installing CUDA version of PyTorch..."
    # Install PyTorch with CUDA support first
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    
    # Install other requirements
    pip install -r requirements.txt
    
    # Verify CUDA installation
    print_status "Verifying CUDA installation..."
    python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
else:
    print('CUDA not available - will use CPU')
"
else
    print_status "Installing CPU version of dependencies..."
    pip install -r requirements.txt
fi

# Create necessary directories
print_status "Creating project directories..."
mkdir -p data/medical_corpus
mkdir -p data/annotated_ner
mkdir -p outputs
mkdir -p logs

# Make scripts executable
print_status "Setting up scripts..."
chmod +x scripts/*.sh

# Create sample data structure
print_status "Creating sample data structure..."

# Create sample medical corpus structure
cat > data/README.md << 'EOF'
# Data Directory Structure

## Medical Corpus (for pretraining)
Place your medical text files in `medical_corpus/`:
- One document per file (.txt format)
- Or one sentence per line
- Example: medical_corpus/pubmed_articles.txt

## Annotated NER Data
Place your annotated NER data in `annotated_ner/`:
- CoNLL format (token <TAB> label per line)
- Separate sentences with blank lines
- Example files:
  - train.txt (training data)
  - dev.txt (development/validation data)
  - test.txt (test data)

### NER Data Format Example:
```
Patient	O
has	O
diabetes	B-DISEASE
mellitus	I-DISEASE
and	O
hypertension	B-DISEASE
.	O

The	O
medication	O
metformin	B-DRUG
was	O
prescribed	O
.	O
```

## Output Structure
The pipeline will create outputs in the following structure:
```
outputs/
├── pretrained_models/     # Continued pretrained models
├── finetuned_models/      # Fine-tuned NER models
├── ensemble/              # Teacher ensemble configuration
├── distilled_model/       # Final compact student model
└── evaluation/            # Evaluation results and reports
```
EOF

# Create a sample configuration validation script
cat > validate_config.py << 'EOF'
#!/usr/bin/env python3
"""
Validate configuration and environment setup
"""
import yaml
import sys
import os

def validate_config():
    try:
        with open('configs/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        print("✓ Configuration file is valid YAML")
        
        # Check required sections
        required_sections = ['models', 'data', 'pretrain', 'finetune', 'ensemble', 'distillation', 'labels']
        for section in required_sections:
            if section not in config:
                print(f"✗ Missing required section: {section}")
                return False
            else:
                print(f"✓ Found section: {section}")
        
        # Check models configuration
        if 'base_models' not in config['models']:
            print("✗ Missing base_models in models section")
            return False
        
        if 'student_model' not in config['models']:
            print("✗ Missing student_model in models section")
            return False
        
        print(f"✓ Base models: {len(config['models']['base_models'])}")
        print(f"✓ Student model: {config['models']['student_model']}")
        print(f"✓ NER labels: {len(config['labels'])}")
        
        return True
        
    except FileNotFoundError:
        print("✗ Configuration file not found: configs/config.yaml")
        return False
    except yaml.YAMLError as e:
        print(f"✗ Configuration file has invalid YAML syntax: {e}")
        return False

def check_dependencies():
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        
        import transformers
        print(f"✓ Transformers: {transformers.__version__}")
        
        import datasets
        print(f"✓ Datasets: {datasets.__version__}")
        
        import seqeval
        print("✓ Seqeval: Available")
        
        import matplotlib
        print(f"✓ Matplotlib: {matplotlib.__version__}")
        
        import pandas
        print(f"✓ Pandas: {pandas.__version__}")
        
        return True
        
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        return False

if __name__ == "__main__":
    print("Validating Medical NER Pipeline Setup")
    print("=" * 40)
    
    print("\n1. Checking configuration...")
    config_valid = validate_config()
    
    print("\n2. Checking dependencies...")
    deps_valid = check_dependencies()
    
    print("\n3. Checking directory structure...")
    required_dirs = ['configs', 'pretrain', 'finetune', 'ensemble', 'distillation', 'evaluation', 'utils', 'scripts', 'data']
    all_dirs_exist = True
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✓ Directory exists: {dir_name}")
        else:
            print(f"✗ Directory missing: {dir_name}")
            all_dirs_exist = False
    
    print("\n" + "=" * 40)
    if config_valid and deps_valid and all_dirs_exist:
        print("✓ Setup validation PASSED")
        print("\nYou're ready to run the Medical NER pipeline!")
        print("\nNext steps:")
        print("1. Add your medical corpus to data/medical_corpus/")
        print("2. Add your annotated NER data to data/annotated_ner/")
        print("3. Run: ./scripts/run_complete_pipeline.sh --help")
        sys.exit(0)
    else:
        print("✗ Setup validation FAILED")
        print("\nPlease fix the issues above before running the pipeline.")
        sys.exit(1)
EOF

chmod +x validate_config.py

# Run validation
print_status "Running setup validation..."
python validate_config.py

if [ $? -eq 0 ]; then
    print_header "================================================="
    print_header "SETUP COMPLETED SUCCESSFULLY!"
    print_header "================================================="
    
    echo ""
    print_status "Environment Summary:"
    echo "  - Python: $($PYTHON_CMD --version)"
    if [ "$SKIP_VENV" = false ]; then
        echo "  - Virtual environment: ${VIRTUAL_ENV_NAME}"
    fi
    echo "  - CUDA support: $([ "$INSTALL_CUDA" = true ] && echo 'Yes' || echo 'No')"
    echo ""
    
    print_status "Project Structure Created:"
    echo "  - data/medical_corpus/     (place your medical texts here)"
    echo "  - data/annotated_ner/      (place your NER training data here)"
    echo "  - outputs/                 (pipeline outputs will be saved here)"
    echo "  - scripts/                 (executable pipeline scripts)"
    echo ""
    
    print_status "Next Steps:"
    echo "1. Prepare your data:"
    echo "   - Medical corpus → data/medical_corpus/"
    echo "   - NER training data → data/annotated_ner/train.txt"
    echo "   - NER test data → data/annotated_ner/test.txt"
    echo ""
    echo "2. Run the complete pipeline:"
    echo "   ./scripts/run_complete_pipeline.sh \\"
    echo "     --medical-corpus data/medical_corpus \\"
    echo "     --ner-data data/annotated_ner/train.txt \\"
    echo "     --test-data data/annotated_ner/test.txt"
    echo ""
    echo "3. Or run individual steps:"
    echo "   ./scripts/01_pretrain_models.sh --help"
    echo "   ./scripts/02_finetune_ner.sh --help"
    echo "   ./scripts/03_create_ensemble.sh --help"
    echo "   ./scripts/04_knowledge_distillation.sh --help"
    echo "   ./scripts/05_evaluate_models.sh --help"
    
    if [ "$SKIP_VENV" = false ]; then
        echo ""
        print_warning "Remember to activate the virtual environment before running scripts:"
        echo "   source ${VIRTUAL_ENV_NAME}/bin/activate"
    fi
    
else
    print_error "Setup validation failed. Please check the issues above."
    exit 1
fi