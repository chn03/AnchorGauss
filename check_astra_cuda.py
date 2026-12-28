"""
检查ASTRA CUDA配置
诊断ASTRA Toolbox和ODL的安装状态
"""
import sys

def check_astra():
    """检查ASTRA Toolbox"""
    print("=" * 60)
    print("Checking ASTRA Toolbox")
    print("=" * 60)
    
    try:
        import astra
        print(f"✓ ASTRA version: {astra.__version__}")
        
        # 检查CUDA支持
        try:
            astra.use_cuda()
            print("✓ ASTRA CUDA support: Available")
            
            # 获取CUDA设备信息
            import astra
            gpu_index = astra.get_gpu_core_count()
            print(f"  GPU core count: {gpu_index}")
            
        except Exception as e:
            print(f"✗ ASTRA CUDA support: Not available")
            print(f"  Error: {e}")
            return False
            
        return True
        
    except ImportError as e:
        print(f"✗ ASTRA not installed: {e}")
        return False


def check_odl():
    """检查ODL配置"""
    print("\n" + "=" * 60)
    print("Checking ODL")
    print("=" * 60)
    
    try:
        import odl
        print(f"✓ ODL version: {odl.__version__}")
        
        # 检查可用的ray transform实现
        print("\nAvailable ray transform implementations:")
        
        try:
            # ODL 1.0+
            available = odl.tomo.AVAILABLE_RAY_TRAFO_IMPLS
        except AttributeError:
            # 旧版本ODL，手动检测
            print("  (Using manual detection for older ODL version)")
            available = []
            test_impls = ['astra_cuda', 'astra_cpu', 'skimage']
            for impl in test_impls:
                try:
                    test_space = odl.uniform_discr([0, 0], [1, 1], [2, 2])
                    test_geom = odl.tomo.parallel_beam_geometry(test_space, num_angles=2)
                    odl.tomo.RayTransform(test_space, test_geom, impl=impl)
                    available.append(impl)
                except:
                    pass
        
        for impl in available:
            print(f"  ✓ {impl}")
        
        # 检查特定实现
        print("\nChecking specific implementations:")
        
        impls_to_check = ['astra_cuda', 'astra_cpu', 'skimage']
        for impl in impls_to_check:
            if impl in available:
                print(f"  ✓ {impl}: Available")
            else:
                print(f"  ✗ {impl}: Not available")
        
        return 'astra_cuda' in available or 'astra_cpu' in available
        
    except ImportError as e:
        print(f"✗ ODL not installed: {e}")
        return False
    except Exception as e:
        print(f"✗ Error checking ODL: {e}")
        return False


def check_pytorch_cuda():
    """检查PyTorch CUDA"""
    print("\n" + "=" * 60)
    print("Checking PyTorch CUDA")
    print("=" * 60)
    
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  ⚠ No CUDA devices available")
            
        return torch.cuda.is_available()
        
    except ImportError as e:
        print(f"✗ PyTorch not installed: {e}")
        return False


def test_simple_projection():
    """测试简单的投影操作"""
    print("\n" + "=" * 60)
    print("Testing Simple Projection")
    print("=" * 60)
    
    try:
        import odl
        import numpy as np
        
        # 创建简单的2D几何
        reco_space = odl.uniform_discr(
            min_pt=[-10, -10], max_pt=[10, 10], shape=[64, 64]
        )
        
        angle_partition = odl.uniform_partition(0, 2 * np.pi, 20)
        detector_partition = odl.uniform_partition(-15, 15, 128)
        
        geometry = odl.tomo.Parallel2dGeometry(
            apart=angle_partition,
            dpart=detector_partition
        )
        
        # 尝试不同的实现
        try:
            available = odl.tomo.AVAILABLE_RAY_TRAFO_IMPLS
        except AttributeError:
            # 手动检测
            available = []
            for impl in ['astra_cuda', 'astra_cpu', 'skimage']:
                try:
                    test_space = odl.uniform_discr([0, 0], [1, 1], [2, 2])
                    test_geom = odl.tomo.parallel_beam_geometry(test_space, num_angles=2)
                    odl.tomo.RayTransform(test_space, test_geom, impl=impl)
                    available.append(impl)
                except:
                    pass
        
        for impl in ['astra_cuda', 'astra_cpu', 'skimage']:
            if impl in available:
                try:
                    print(f"\nTesting {impl}...")
                    ray_trafo = odl.tomo.RayTransform(
                        reco_space, geometry, impl=impl
                    )
                    
                    # 创建测试图像
                    phantom = odl.phantom.shepp_logan(reco_space, modified=True)
                    
                    # 执行投影
                    sinogram = ray_trafo(phantom)
                    
                    print(f"  ✓ {impl} works!")
                    print(f"    Sinogram shape: {sinogram.shape}")
                    
                except Exception as e:
                    print(f"  ✗ {impl} failed: {e}")
            else:
                print(f"\n  - {impl}: Not available")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def provide_solutions():
    """提供解决方案"""
    print("\n" + "=" * 60)
    print("Solutions")
    print("=" * 60)
    
    print("\n1. 如果ASTRA CUDA不可用，但ASTRA CPU可用:")
    print("   - 代码已自动回退到astra_cpu")
    print("   - 训练会慢一些，但可以正常运行")
    
    print("\n2. 如果ASTRA完全不可用:")
    print("   安装ASTRA:")
    print("   conda install -c astra-toolbox astra-toolbox")
    print("   或")
    print("   pip install astra-toolbox")
    
    print("\n3. 如果需要CUDA加速:")
    print("   a. 确保安装了NVIDIA驱动和CUDA toolkit")
    print("   b. 重新安装ASTRA with CUDA:")
    print("      conda install -c astra-toolbox/label/dev astra-toolbox")
    
    print("\n4. 检查CUDA版本兼容性:")
    print("   nvidia-smi  # 查看CUDA版本")
    print("   确保PyTorch和ASTRA的CUDA版本匹配")


def main():
    print("\n" + "=" * 60)
    print("ASTRA CUDA Diagnostic Tool")
    print("=" * 60)
    
    results = {
        'astra': check_astra(),
        'odl': check_odl(),
        'pytorch_cuda': check_pytorch_cuda(),
    }
    
    # 运行投影测试
    test_simple_projection()
    
    # 提供解决方案
    provide_solutions()
    
    # 总结
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    all_ok = all(results.values())
    
    if all_ok:
        print("✓ All checks passed! You can use CUDA acceleration.")
    else:
        print("⚠ Some checks failed. Review the output above.")
        print("\nFailed checks:")
        for key, value in results.items():
            if not value:
                print(f"  - {key}")
    
    print("\n" + "=" * 60)
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
