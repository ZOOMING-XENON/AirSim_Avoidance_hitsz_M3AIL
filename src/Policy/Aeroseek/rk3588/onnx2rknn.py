import os
import cv2
import sys
import time
import urllib
import traceback
import numpy as np
from rknn.api import RKNN

# Model from https://github.com/airockchip/rknn_model_zoo
ONNX_MODEL = 'src/Policy/Aeroseek/ckpts/20250913_203857.onnx'
RKNN_MODEL = os.path.splitext(ONNX_MODEL)[0] + '.rknn'
DATASETS = None
# DATASETS = 'datasets.txt'
QUANTIZE_ON = False
LOG_FILE = './convert.log'

if __name__ == '__main__':
    # Create RKNN object
    rknn = RKNN(verbose=True, verbose_file=LOG_FILE)

    # pre-process config
    print('--> Config model')
    rknn.config(target_platform='rk3588')
    print('done')

    # Load ONNX model
    print('--> Loading model')
    ret = rknn.load_onnx(model=ONNX_MODEL, inputs=['depth', 'obs_s'], input_size_list=[[1, 1, 96, 160], [1, 9]],outputs=['output'])
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=QUANTIZE_ON, dataset=DATASETS)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export RKNN model
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    rknn.release()
