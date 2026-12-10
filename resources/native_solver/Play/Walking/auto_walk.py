#!/usr/bin/env python3
"""命令行桥接器：直接写 USER_COMMAND 共享内存，驱动 BRUCE 步行。

用于替代 top_level 的键盘输入（键盘通道在无头/远程场景下不可靠）。

用法：
    python3 Play/Walking/auto_walk.py --mode 1 --vx 0.02

运行中可修改 /tmp/bruce_cmd.json 里的字段即时生效：
    {"mode": 1, "vx": 0.02, "vy": 0.0, "yaw": 0.0}
"""
import argparse
import json
import os
import time

import numpy as np

import Settings.BRUCE_data as RDS  # noqa: F401  (确保共享内存段已连接)
import Startups.memory_manager as MM

CMD_FILE = '/tmp/bruce_cmd.json'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_cmd_file(defaults):
    try:
        with open(CMD_FILE, 'r') as f:
            data = json.load(f)
        for k in defaults:
            if k in data:
                defaults[k] = data[k]
    except (IOError, ValueError):
        pass
    return defaults


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=int, default=0, help='0=平衡 1=行走')
    parser.add_argument('--vx', type=float, default=0.0, help='前后速度 m/s')
    parser.add_argument('--vy', type=float, default=0.0, help='横向速度 m/s')
    parser.add_argument('--yaw', type=float, default=0.0, help='偏航角速度 rad/s')
    parser.add_argument('--clearance', type=float, default=0.05, help='落脚高度 m')
    args = parser.parse_args()

    cmd = {'mode': args.mode, 'vx': args.vx, 'vy': args.vy, 'yaw': args.yaw,
           'clearance': args.clearance}

    print('[auto_walk] 启动，命令文件: %s' % CMD_FILE, flush=True)
    print('[auto_walk] 初始命令: %s' % cmd, flush=True)

    last_display = 0.0
    while True:
        cmd = read_cmd_file(cmd)

        # 标记线程存活，与 top_level 的行为保持一致
        MM.THREAD_STATE.set({'top_level': np.array([1.0])}, opt='only')

        MM.USER_COMMAND.set({
            'time_stamp':                  np.array([time.time()]),
            'mode':                        np.array([float(cmd['mode'])]),
            'com_xy_velocity':             np.array([cmd['vx'], cmd['vy']]),
            'yaw_rate':                    np.array([cmd['yaw']]),
            'com_position_change_scaled':  np.zeros(3),
            'body_euler_angle_change':     np.zeros(3),
            'right_foot_yaw_angle_change': np.zeros(1),
            'left_foot_yaw_angle_change':  np.zeros(1),
            'foot_clearance':              np.array([cmd.get('clearance', 0.05)]),
            'cooling_speed':               np.zeros(1),
            'dcm_offset_compensation':     np.zeros(2),
            'com_offset_compensation':     np.zeros(1),
        }, opt='only')

        now = time.time()
        if now - last_display > 0.5:
            last_display = now
            try:
                st = MM.ESTIMATOR_STATE.get()
                eul = st['body_euler_ang']
                com = st['com_position']
                fc = st['foot_contacts']
                print('[auto_walk] mode=%d vx=%.3f vy=%.3f | rpy=[%.1f %.1f %.1f] deg | '
                      'com=[%.3f %.3f %.3f] | contact=%s' % (
                          cmd['mode'], cmd['vx'], cmd['vy'],
                          eul[0], eul[1], eul[2],
                          com[0], com[1], com[2],
                          np.array2string(fc, precision=0, separator=',')), flush=True)
            except Exception as error:
                print('[auto_walk] mode=%d vx=%.3f vy=%.3f | status error: %s' % (
                    cmd['mode'], cmd['vx'], cmd['vy'], error), flush=True)

        time.sleep(0.05)  # 20 Hz


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[auto_walk] 退出', flush=True)
