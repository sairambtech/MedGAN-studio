#!/usr/bin/env python3
"""
Device Verification Script
Run this to verify that Intel Arc GPU or CPU is properly configured.

Usage:
    python verify_device.py
"""

import sys
import torch

def verify_device():
    """Check and report device configuration."""
    print("=" * 70)
    print("MedGAN Studio - Device Verification")
    print("=" * 70)
    
    # Import device info from config
    try:
        from pipeline.config import DEVICE, XPU_AVAILABLE, log_device_info
    except ImportError:
        print("❌ Error: Could not import from pipeline.config")
        sys.exit(1)
    
    print(f"\n✓ PyTorch Version: {torch.__version__}")
    print(f"\n✓ Device Info: {log_device_info()}")
    print(f"\n✓ Active Device: {DEVICE}")
    print(f"✓ Intel XPU Available: {XPU_AVAILABLE}")
    
    # Test tensor operations on device
    print("\n" + "=" * 70)
    print("Testing Tensor Operations...")
    print("=" * 70)
    
    try:
        # Create and move tensor
        test_tensor = torch.randn(2, 3, 4, 4)
        test_tensor = test_tensor.to(DEVICE)
        print(f"✓ Tensor creation: Success")
        print(f"✓ Tensor device: {test_tensor.device}")
        print(f"✓ Tensor dtype: {test_tensor.dtype}")
        
        # Perform a simple operation
        result = test_tensor * 2
        print(f"✓ Tensor operation: Success")
        
        # Move back to CPU for inspection if on GPU
        if str(DEVICE) != "cpu":
            result_cpu = result.cpu()
            print(f"✓ Device transfer (→CPU): Success")
        
    except Exception as e:
        print(f"❌ Tensor operation failed: {e}")
        sys.exit(1)
    
    # Additional Intel XPU info if available
    if XPU_AVAILABLE:
        print("\n" + "=" * 70)
        print("Intel XPU Details")
        print("=" * 70)
        
        try:
            import torch.xpu
            print(f"✓ torch.xpu module loaded")
            
            # Try to get GPU name
            try:
                if hasattr(torch.xpu, 'get_device_name'):
                    gpu_name = torch.xpu.get_device_name(0)
                    print(f"✓ GPU Name: {gpu_name}")
            except Exception:
                pass
            
            # Get device count
            try:
                if hasattr(torch.xpu, 'device_count'):
                    count = torch.xpu.device_count()
                    print(f"✓ Device Count: {count}")
            except Exception:
                pass
                
        except ImportError:
            print("⚠️  Intel Extension for PyTorch not fully loaded")
    else:
        print("\n" + "=" * 70)
        print("Running on CPU")
        print("=" * 70)
        print("ℹ️  Intel XPU not available. Using CPU.")
        print("To enable Intel Arc GPU support, install:")
        print("  pip install intel-extension-for-pytorch")
    
    print("\n" + "=" * 70)
    print("✅ All checks passed! Ready to train.")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    verify_device()
