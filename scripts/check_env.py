#!/usr/bin/env python3
import sys, importlib, subprocess

print('python_exe', sys.executable)
print('python_ver', sys.version)

def run_pip_show():
    try:
        out = subprocess.check_output([sys.executable, '-m', 'pip', 'show', 'torch'], text=True)
        print('pip_show_torch:')
        print(out)
    except subprocess.CalledProcessError as e:
        print('pip_show_failed', e)
    except Exception as e:
        print('pip_show_error', e)

try:
    import torch
    print('torch', torch.__version__)
    try:
        cuda = torch.cuda.is_available()
        print('cuda_available', cuda)
        if cuda:
            print('cuda_count', torch.cuda.device_count())
            try:
                print('device', torch.cuda.get_device_name(0))
            except Exception as e:
                print('device_name_error', e)
    except Exception as e:
        print('cuda_check_error', e)
    run_pip_show()
except Exception as e:
    print('torch_error', e)
    run_pip_show()

print('clip_installed', importlib.util.find_spec('clip') is not None)
