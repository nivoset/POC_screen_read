"""Utility functions for GPU/CUDA detection and configuration."""
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


def is_cuda_available() -> bool:
    """
    Check if CUDA is available for PyTorch.
    
    Returns:
        bool: True if CUDA is available, False otherwise
    """
    if not TORCH_AVAILABLE:
        return False
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def get_device() -> str:
    """
    Get the best available device for PyTorch operations.
    
    Returns:
        str: 'cuda' if CUDA is available, 'cpu' otherwise
    """
    return 'cuda' if is_cuda_available() else 'cpu'


def get_cuda_info() -> dict:
    """
    Get CUDA device information if available.
    
    Returns:
        dict: Dictionary with CUDA info, or empty dict if not available
    """
    info = {}
    if not TORCH_AVAILABLE:
        info['available'] = False
        info['device'] = 'cpu'
        info['error'] = 'PyTorch not available'
        return info
    
    try:
        if torch.cuda.is_available():
            info['available'] = True
            info['device_count'] = torch.cuda.device_count()
            info['current_device'] = torch.cuda.current_device()
            info['device_name'] = torch.cuda.get_device_name(0)
            info['device'] = 'cuda'
        else:
            info['available'] = False
            info['device'] = 'cpu'
    except Exception as e:
        info['available'] = False
        info['error'] = str(e)
        info['device'] = 'cpu'
    
    return info


def print_gpu_info():
    """Print GPU/CUDA information to console."""
    info = get_cuda_info()
    if info.get('available', False):
        print(f"CUDA available: {info['device_name']} (Device {info['current_device']})")
        print(f"Using device: {info['device']}")
    else:
        print("CUDA not available. Using CPU.")
        if 'error' in info:
            print(f"Error: {info['error']}")

