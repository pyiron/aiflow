# HPC Setup Guide for PyIron AI Flow

This guide provides comprehensive instructions for setting up and using PyIron AI Flow on HPC clusters with SLURM and VS Code Remote SSH integration.

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Initial Setup](#initial-setup)
4. [VS Code Remote SSH Configuration](#vs-code-remote-ssh-configuration)
5. [Running Jobs on HPC](#running-jobs-on-hpc)
6. [Workflows](#workflows)
7. [Troubleshooting](#troubleshooting)
8. [Advanced Configuration](#advanced-configuration)

## Overview

This setup provides:

- **Seamless Development**: Edit files locally with VS Code UI while executing on HPC
- **Resource Management**: SLURM handles job scheduling and resource allocation
- **Environment Isolation**: Conda environment in custom location (`/cmmc/ptmp/neugebau/aiflow`)
- **Multiple Workflows**: Support for interactive development, batch workflows, and Jupyter notebooks
- **Full Integration**: VS Code Remote SSH with extensions running on remote

## Prerequisites

### On Your Local Machine

1. **VS Code** installed
2. **Remote - SSH extension** installed
3. **SSH key** configured for GitHub access (if using SSH)
4. **Git** installed

### On the HPC Cluster

1. **SSH access** to the cluster
2. **Conda module** available
3. **SLURM** job scheduler
4. **Sufficient quota** in `/cmmc/ptmp/neugebau`

### Required Software Versions

- Python 3.11+
- Conda (any recent version)
- SLURM 20.x+

## Initial Setup

### Step 1: Clone the Repository on HPC

SSH into your HPC cluster and clone the repository:

```bash
ssh your-username@hpc-cluster
cd $HOME  # or /cmmc/ptmp/neugebau
git clone -b joerg git@github.com:JNmpi/pyiron_aiflow.git
cd pyiron_aiflow
```

### Step 2: Run the Automated Setup Script

The setup script automates environment creation and package installation:

```bash
cd /cmmc/ptmp/neugebau/pyiron_aiflow
bash hpc_setup.sh
```

This script will:

1. Create directories in `/cmmc/ptmp/neugebau`
2. Configure conda environment variables
3. Create conda environment from `environment.yml`
4. Install all packages in editable mode
5. Verify installation with tests
6. Create helper scripts for activation

### Step 3: Configure Shell Environment

Add the following to your `~/.bashrc` or `~/.zshrc`:

```bash
# PyIron AI Flow HPC Setup
source /cmmc/ptmp/neugebau/pyiron_aiflow/bashrc_aiflow.sh
```

Then reload your shell:

```bash
source ~/.bashrc
```

Now you can activate the environment with:

```bash
aiflow
# or
aiflowenv
```

### Step 4: Verify Installation

```bash
# Activate environment
aiflow

# Test imports
python -c "import pyiron_core; print(pyiron_core.__file__)"
python -c "import pyironflow; print(pyironflow.__file__)"

# Run unit tests
python -m pytest tests/unit/core/ -v
```

## VS Code Remote SSH Configuration

### Step 1: Configure SSH

Copy the example configuration:

```bash
mkdir -p ~/.ssh
cp .ssh/config.example ~/.ssh/config
```

Edit `~/.ssh/config` on your local machine:

```ssh
Host hpc-cluster
    HostName your-hpc-cluster.example.com
    User your-username
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

Replace with your actual:
- HPC cluster hostname
- Your username
- SSH key path (if different from `~/.ssh/id_ed25519`)

### Step 2: Test SSH Connection

On your local machine:

```bash
ssh hpc-cluster
```

You should be able to login without password prompts.

### Step 3: Connect VS Code to HPC

1. Open VS Code on your local machine
2. Press `F1` (or `Cmd+Shift+P` on Mac)
3. Type "Remote-SSH: Connect to Host..."
4. Select "hpc-cluster"
5. When prompted, select the aiflow environment:
   - Command Palette → "Python: Select Interpreter"
   - Navigate to: `/cmmc/ptmp/neugebau/aiflow/bin/python`

### Step 4: Open Project

1. File → Open Folder
2. Navigate to: `/cmmc/ptmp/neugebau/pyiron_aiflow`
3. Select the folder

Now you can edit files with the full VS Code experience while they're on the remote HPC system!

### Useful VS Code Extensions for HPC

Install these extensions on the remote (they'll be downloaded automatically):

- **Python** (Microsoft)
- **Jupyter** (Microsoft)
- **GitLens** (GitKraken)
- **SLURM** (if available)

## Running Jobs on HPC

### 1. Interactive Development Job

For lightweight testing and debugging:

```bash
# Submit job
./slurm/submit_dev.sh

# With custom resources
./slurm/submit_dev.sh --cpus 16 --mem 64 --time 8

# Or直接提交
sbatch slurm/interactive_dev.sbatch
```

**Default resources:**
- CPUs: 8
- Memory: 32GB
- Time: 4 hours

**Monitor job:**
```bash
squeue -u $USER
```

**Attach to interactive session:**
```bash
sattach <jobid>
```

**Usage workflow:**
1. Submit interactive job
2. Wait for job to start
3. Use `sattach` to connect
4. Run commands and test code
5. Cancel job when done: `scancel <jobid>`

### 2. Production Workflow Job

For running actual computational workflows:

```bash
# Submit a specific script
sbatch --export=PYTHON_SCRIPT=my_workflow.py slurm/workflow.sbatch

# With custom resources
sbatch --cpus-per-task=32 --mem=128G --time=48:00:00 \
  --export=PYTHON_SCRIPT=my_workflow.py \
  slurm/workflow.sbatch
```

**Default resources:**
- CPUs: 16
- Memory: 64GB
- Time: 24 hours

**Monitor job:**
```bash
squeue -u $USER
tail -f logs/workflow_<jobid>.out
```

**Check results:**
```bash
cat logs/workflow_<jobid>.err
cat logs/workflow_<jobid>_execution.log
```

### 3. Jupyter Lab Job

For interactive notebook development:

```bash
# Submit job
./slurm/submit_jupyter.sh

# With custom resources
./slurm/submit_jupyter.sh --cpus 16 --mem 64 --time 12
```

**Connect to Jupyter:**

1. Check the log file for connection info:
   ```bash
   cat logs/jupyter_<jobid>.out
   ```
   Note the `Jupyter port` and `Node hostname`

2. Create SSH tunnel from your local machine:
   ```bash
   ssh -L <local_port>:<node_hostname>:<remote_port> your-username@hpc-cluster
   ```
   Example:
   ```bash
   ssh -L 8888:node123.hpc-cluster:8889 your-username@hpc-cluster
   ```

3. Open browser and navigate to:
   ```
   http://localhost:8888
   ```

4. Work in Jupyter Lab with full HPC compute resources

**Default resources:**
- CPUs: 8
- Memory: 32GB
- Time: 8 hours

## Workflows

### Workflow 1: Pure VS Code Development

**Best for**: Algorithm development, code refactoring, testing small scripts

```bash
# 1. Connect VS Code Remote SSH to login node
# 2. Edit files in VS Code
# 3. Run tests in VS Code terminal
# 4. Use git for version control
```

### Workflow 2: Interactive Development with SLURM

**Best for**: Testing with actual resources, debugging compute-intensive code

```bash
# 1. Submit interactive job
./slurm/submit_dev.sh --cpus 16 --mem 64 --time 8

# 2. Monitor job status
squeue -u $USER

# 3. When job starts, attach to it
sattach <jobid>

# 4. Run your tests and experiments

# 5. Detach and cancel when done
scancel <jobid>
```

### Workflow 3: Production Workflow Execution

**Best for**: Running long simulations, batch processing

  ```bash
  # 1. Create your workflow script
  cat > my_simulation.py <<'EOF'
  from pyiron_core import Workflow, as_function_node
  # Your workflow code here
  EOF

  # 2. Submit to SLURM
  sbatch --export=PYTHON_SCRIPT=my_simulation.py slurm/workflow.sbatch

# 3. Monitor progress
watch -n 10 'squeue -u $USER'

# 4. Check logs
tail -f logs/workflow_<jobid>.out

# 5. Analyze results when complete
```

### Workflow 4: Jupyter Notebook Development

**Best for**: Interactive data analysis, visualization, exploratory work

```bash
# 1. Submit Jupyter job
./slurm/submit_jupyter.sh

# 2. Create SSH tunnel (get details from log)
ssh -L 8889:node123.hpc-cluster:9999 your-username@hpc-cluster

# 3. Open browser to http://localhost:8889

# 4. Work in Jupyter Lab

# 5. Remember to cancel job when done!
scancel <jobid>
```

## Troubleshooting

### SSH Connection Issues

**Problem**: Can't connect via SSH

**Solutions**:
```bash
# Test SSH connection
ssh -v hpc-cluster

# Check SSH key permissions
chmod 600 ~/.ssh/id_ed25519
chmod 644 ~/.ssh/id_ed25519.pub

# Verify SSH config
cat ~/.ssh/config
```

### Conda Environment Issues

**Problem**: Can't activate environment

**Solutions**:
```bash
# Check if environment exists
conda env list

# Recreate environment
cd /cmmc/ptmp/neugebau/pyiron_aiflow
bash hpc_setup.sh

# Manually activate
module load conda
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /cmmc/ptmp/neugebau/aiflow
```

### SLURM Job Won't Start

**Problem**: Job stays in `PD` (pending) state

**Solutions**:
```bash
# Check partition status
sinfo

# Check your job details
scontrol show job <jobid>

# Check queue
squeue

# Try different partition
sbatch --partition=debug slurm/interactive_dev.sbatch
```

### Out of Memory Errors

**Problem**: Job killed due to OOM

**Solutions**:
```bash
# Increase memory allocation
sbatch --mem=128G slurm/workflow.sbatch

# Check job statistics
sacct -j <jobid> --format=JobID,JobName,MaxRSS,State,ExitCode

# Optimize your code
```

### Jupyter Connection Issues

**Problem**: Can't connect to Jupyter

**Solutions**:
```bash
# Check if job is running
squeue -u $USER

# Check log file
tail -50 logs/jupyter_<jobid>.out

# Verify SSH tunnel
netstat -an | grep 8889

# Check firewall
telnet localhost 8889
```

### VS Code Extension Issues

**Problem**: Extensions not working on remote

**Solutions**:
1. Reinstall extensions locally
2. VS Code will auto-install them on remote
3. Check: View → Extensions → Select "Local - Installed"
4. Click "Install in SSH: hpc-cluster"

## Advanced Configuration

### Custom Environment Location

If you need to use a different location:

1. Edit `hpc_setup.sh`:
```bash
CONDA_ENV_PATH="/custom/path/aiflow"
CONDA_PKGS_DIR="/custom/path/conda_pkgs"
CONDA_ENVS_DIR="/custom/path/conda_envs"
```

2. Run setup again

### Custom SLURM Partitions

Edit the `.sbatch` files to use different partitions:

```bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu_qos

# Add GPU resources
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpus=8
```

### Email Notifications

Add to your `.sbatch` files:

```bash
#SBATCH --mail-type=ALL
#SBATCH --mail-user=your-email@example.com
```

### Job Dependencies

Chain jobs together:

```bash
# Submit first job
JOBID1=$(sbatch --parsable slurm/workflow.sbatch)

# Submit second job to run after first completes
sbatch --dependency=afterok:$JOBID1 slurm/workflow.sbatch

# Submit third job to run after either completes
sbatch --dependency=afterany:$JOBID1 slurm/workflow.sbatch
```

### Array Jobs

Run multiple instances:

```bash
# Submit array of 10 jobs
sbatch --array=0-9 slurm/workflow.sbatch

# In your script, use $SLURM_ARRAY_TASK_ID
python script.py --task $SLURM_ARRAY_TASK_ID
```

### Environment Backup

Save your conda environment for recreation:

```bash
# Export environment
conda env export -p /cmmc/ptmp/neugebau/aiflow > aiflow_env.yml

# To recreate later
conda env create -f aiflow_env.yml -p /cmmc/ptmp/neugebau/aiflow
```

## Best Practices

### Resource Estimation

Start small and scale up:

1. **Testing phase**: 4-8 CPUs, 16-32 GB, 2-4 hours
2. **Development phase**: 8-16 CPUs, 32-64 GB, 4-8 hours
3. **Production phase**: 16-32 CPUs, 64-128 GB, 12-24 hours
4. **Heavy simulations**: 32-64 CPUs, 128-256 GB, 24-48+ hours

### Code Optimization

- Profile your code before scaling up
- Use vectorized operations (NumPy, pandas)
- Minimize I/O operations
- Use checkpointing for long jobs
- Parallelize where appropriate

### Job Management

- Use meaningful job names: `--job-name=my-experiment-001`
- Add descriptions in comments
- Keep logs organized
- Clean up old log files regularly
- Document your workflow parameters

### Git Workflow

- Branch for each experiment
- Commit frequently with descriptive messages
- Push to remote regularly
- Use tags for important results
- Keep `.gitignore` updated

## Quick Reference

### Common Commands

```bash
# Environment
aiflow                            # Activate environment
conda deactivate                  # Deactivate
python -m pytest tests/           # Run tests

# SLURM
squeue -u $USER                   # Your jobs
scontrol show job <jobid>         # Job details
scancel <jobid>                   # Cancel job
sbatch slurm/workflow.sbatch      # Submit job

# Logs
tail -f logs/workflow_<jobid>.out # Follow output
cat logs/workflow_<jobid>.err     # View errors

# Jupyter
./slurm/submit_jupyter.sh         # Submit Jupyter job
ssh -L 8889:node:9999 user@host   # Create tunnel
```

### File Locations

```
/cmmc/ptmp/neugebau/
├── aiflow/                       # Conda environment
├── conda_pkgs/                   # Conda packages cache
└── pyiron_aiflow/                # Repository clone
    ├── slurm/                    # SLURM scripts
    ├── logs/                     # Job logs
    └── scripts/                  # Helper scripts
```

## Getting Help

### Documentation

- **SLURM documentation**: https://slurm.schedmd.com/documentation.html
- **VS Code Remote SSH**: https://code.visualstudio.com/docs/remote/ssh
- **Conda documentation**: https://docs.conda.io/

### Cluster-specific Help

Check your cluster's documentation for:
- Available partitions
- Resource limits
- Module system
- Queue policies
- Best practices

## Summary

With this setup, you can:

✅ Develop seamlessly with VS Code Remote SSH  
✅ Run jobs with appropriate resource allocation  
✅ Use interactive sessions for debugging  
✅ Submit batch jobs for production runs  
✅ Work with Jupyter notebooks on HPC  
✅ Manage workflows with SLURM  
✅ Scale from testing to production  

Happy computing on the HPC cluster!