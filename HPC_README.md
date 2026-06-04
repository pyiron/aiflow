# HPC Setup for PyIron AI Flow

This directory contains everything you need to set up and run PyIron AI Flow on HPC clusters with SLURM and VS Code Remote SSH integration.

## Quick Start

### 1. Clone on HPC
```bash
ssh your-username@hpc-cluster
git clone -b joerg git@github.com:JNmpi/pyiron_aiflow.git
cd pyiron_aiflow
```

### 2. Run Setup Script
```bash
bash hpc_setup.sh
```

### 3. Start Using
```bash
# Interactive development
./slurm/submit_dev.sh

# Production workflow
sbatch --export=PYTHON_SCRIPT=my_script.py slurm/workflow.sbatch

# Jupyter notebook
./slurm/submit_jupyter.sh
```

## Documentation

**📖 Complete Guide**: See [docs/HPC_SETUP.md](docs/HPC_SETUP.md) for detailed instructions covering:
- Initial setup and configuration
- VS Code Remote SSH integration
- SLURM job management
- Multiple workflows (dev, batch, Jupyter)
- Troubleshooting and best practices

## Files Created

```
pyiron_aiflow/
├── hpc_setup.sh              # Automated setup script
├── .ssh/
│   └── config.example        # SSH configuration template
├── slurm/
│   ├── interactive_dev.sbatch  # Interactive development job
│   ├── workflow.sbatch         # Production workflow job
│   ├── jupyter.sbatch          # Jupyter Lab job
│   ├── submit_dev.sh           # Dev job helper
│   ├── submit_jupyter.sh       # Jupyter job helper
│   └── README.md              # SLURM documentation
├── docs/
│   └── HPC_SETUP.md          # Complete setup guide
└── scripts/                  # Helper scripts (auto-created)
```

## Key Features

✅ **Automated Setup**: One script to configure everything  
✅ **VS Code Integration**: Full IDE experience on remote HPC  
✅ **Multiple Job Types**: Interactive, batch, and Jupyter  
✅ **Resource Management**: SLURM-based job scheduling  
✅ **Environment Isolation**: Conda environment in custom location  
✅ **Comprehensive Docs**: Step-by-step guide and troubleshooting  

## Configuration

**Conda Environment**: `/cmmc/ptmp/neugebau/aiflow`  
**Project Directory**: `/cmmc/ptmp/neugebau/pyiron_aiflow`

## Workflows

1. **Pure VS Code Dev**: Edit and test on login node
2. **Interactive SLURM**: Allocate resources for testing
3. **Batch Jobs**: Run long simulations
4. **Jupyter Lab**: Interactive notebook work with HPC resources

## Common Commands

```bash
# Environment
aiflow                    # Activate environment
python -m pytest tests/   # Run tests

# SLURM
squeue -u $USER          # Your jobs
scancel <jobid>          # Cancel job

# Logs
tail -f logs/dev_<jobid>.out
```

## Help

- **Full Documentation**: [docs/HPC_SETUP.md](docs/HPC_SETUP.md)
- **SLURM Scripts**: [slurm/README.md](slurm/README.md)
- **VS Code Setup**: See docs for Remote SSH configuration

## Next Steps

1. Read [docs/HPC_SETUP.md](docs/HPC_SETUP.md) for complete setup instructions
2. Configure SSH and VS Code Remote SSH
3. Run `hpc_setup.sh` to set up the environment
4. Start with interactive development job
5. Scale up to production workflows as needed

Happy computing! 🚀