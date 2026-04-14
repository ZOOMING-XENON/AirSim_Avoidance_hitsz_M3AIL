1. 板载调试，启动rknn_server
`nohup /usr/bin/rknn_server >/dev/null&`
2. 查看NPU使用状态
`watch -n 0.1 sudo cat /sys/kernel/debug/rknpu/load`