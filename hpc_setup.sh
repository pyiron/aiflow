#!/bin/bash
# HPC Setup Script for PyIron AI Flow
# This script automates the setup of conda environment and packages on HPC clusters

set -e  # Exit on error

# Configuration
CONDA_ENV_PATH="/cmmc/ptmp/neugebau/aiflow"
CONDA_PKGS_DIR="/cmmc/ptmp/neugebau/conda_pkgs"
CONDA_ENVS_DIR="/cmmc/ptmp/neugebau/conda_envs"
LOG_FILE="hpc_setup_$(date +%Y%m%d_%H%M%S).log"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') - $1" | tee -a "$LOG_FILE"
}

# Error handling
error_exit() {
    echo -e "${RED}ERROR: $1${NC}" | tee -a "$LOG_FILE"
    exit 1
}

# Success message
success() {
    echo -e "${GREEN}✓ $1${NC}" | tee -a "$LOG_FILE"
}

# Warning message
warning() {
    echo -e "${YELLOW}⚠ $1${NC}" | tee -a "$LOG_FILE"
}

log "Starting HPC setup for PyIron AI Flow"
log "======================================"

# Check if we're in the correct directory
if [ ! -f "environment.yml" ]; then
    error_exit "environment.yml not found. Please run this script from the pyiron_aiflow root directory."
fi

# Step 1: Create directories
log "Step 1: Creating directories..."
mkdir -p "$CONDA_ENV_PATH" || error_exit "Failed to create conda env directory"
mkdir -p "$CONDA_PKGS_DIR" || error_exit "Failed to create conda pkgs directory"
mkdir -p "$CONDA_ENVS_DIR" || error_exit "Failed to create conda envs directory"
success "Directories created"

# Step 2: Check for conda module
log "Step 2: Checking for conda..."
if ! command -v conda &> /dev/null; then
    warning "Conda not found in PATH. Attempting to load conda module..."
    module load conda 2>/dev/null || error_exit "Failed to load conda module. Please load conda manually."
fi
success "Conda found: $(conda --version)"

# Step 3: Set conda environment variables
log "Step 3: Configuring conda environment variables..."
export CONDA_PKGS_DIRS="$CONDA_PKGS_DIR"
export CONDA_ENVS_DIRS="$CONDA_ENVS_DIR"
success "Conda environment variables set"

# Step 4: Check if environment already exists
if [ -d "$CONDA_ENV_PATH" ]; then
    warning "Conda environment already exists at $CONDA_ENV_PATH"
    read -p "Do you want to remove and recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        log "Removing existing environment..."
        conda env remove -p "$CONDA_ENV_PATH" -y || error_exit "Failed to remove existing environment"
        success "Existing environment removed"
    else
        warning "Skipping environment creation"
        log "Skipping to package installation..."
        goto_install=1
    fi
fi

# Step 5: Create conda environment
if [ -z "$goto_install" ]; then
    log "Step 4: Creating conda environment from environment.yml..."
    if conda env create -f environment.yml -p "$CONDA_ENV_PATH" 2>&1 | tee -a "$LOG_FILE"; then
        success "Conda environment created successfully"
    else
        error_exit "Failed to create conda environment"
    fi
fi

# Step 6: Activate environment
log "Step 5: Activating conda environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PATH" || error_exit "Failed to activate environment"
success "Environment activated: $(which python)"

# Step 7: Install packages in editable mode
log "Step 6: Installing packages in editable mode..."
for pkg in pyiron_core pyiron_database pyiron_nodes pyironflow pyiron_ai pyiron_ai_nodes; do
    if [ -d "$pkg" ]; then
        log "Installing $pkg..."
        if pip install -e "./$pkg" 2>&1 | tee -a "$LOG_FILE"; then
            success "$pkg installed"
        else
            error_exit "Failed to install $pkg"
        fi
    else
        warning "Skipping $pkg (directory not found)"
    fi
done

# Step 8: Verify installation
log "Step 7: Verifying installation..."
python -c "import pyiron_core; print('✓ pyiron_core imported')" || error_exit "Failed to import pyiron_core"
python -c "import pyiron_database; print('✓ pyiron_database imported')" || warning "Failed to import pyiron_database"
python -c "import pyiron_nodes; print('✓ pyiron_nodes imported')" || warning "Failed to import pyiron_nodes"
python -c "import pyironflow; print('✓ pyironflow imported')" || warning "Failed to import pyironflow"
success "Installation verified"

# Step 9: Run tests
log "Step 8: Running basic tests..."
if python -m pytest tests/unit/core/ -v -x 2>&1 | tee -a "$LOG_FILE"; then
    success "Basic tests passed"
else
    warning "Some tests failed, but setup completed"
fi

# Step 10: Create activation script
log "Step 9: Creating activation helper script..."
cat > activate_aiflow.sh <<'EOF'
#!/bin/bash
# Helper script to activate aiflow environment
set -e

CONDA_ENV_PATH="/cmmc/ptmp/neugebau/aiflow"

# Load conda
if ! command -v conda &> /dev/null; then
    module load conda
fi

# Activate environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PATH"

echo "aiflow environment activated"
echo "Python: $(python --version)"
echo "Python path: $(which python)"
EOF
chmod +x activate_aiflow.sh
success "Activation script created: activate_aiflow.sh"

# Step 11: Create bashrc configuration snippet
log "Step 10: Creating bashrc configuration snippet..."
cat > bashrc_aiflow.sh <<EOF
# PyIron AI Flow HPC Setup
# Add these lines to your ~/.bashrc or ~/.zshrc

export CONDA_PKGS_DIR="$CONDA_PKGS_DIR"
export CONDA_ENVS_DIR="$CONDA_ENVS_DIR"
alias aiflow='source $(pwd)/activate_aiflow.sh'
alias aiflowenv='conda activate "$CONDA_ENV_PATH"'
EOF
success "Bashrc configuration snippet created: bashrc_aiflow.sh"

# Final summary
log "======================================"
log "HPC Setup Complete!"
log "======================================"
log ""
log "Next steps:"
log "1. Add the following to your ~/.bashrc or ~/.zshrc:"
log "   source $(pwd)/bashrc_aiflow.sh"
log ""
log "2. Reload your shell or run:"
log "   source ~/.bashrc"
log ""
log "3. Activate the environment with:"
log "   aiflow"
log "   or"
log "   aiflowenv"
log ""
log "4. Verify installation:"
log "   python -c 'import pyiron_core; print(pyiron_core.__file__)'"
log ""
log "Log file: $LOG_FILE"
log "======================================"

success "Setup completed successfully!"