#!usr/bin/env python
__author__    = "Westwood Robotics Corporation"
__email__     = "info@westwoodrobotics.io"
__copyright__ = "Copyright 2024 Westwood Robotics Corporation"
__date__      = "February 29, 2024"
__project__   = "BRUCE"
__version__   = "0.0.5"
__status__    = "Product"

'''
Script for monitoring sense data
'''

import sys
import time
import matplotlib.pyplot as plt
from Settings.BRUCE_macros import *
from Library.BRUCE_SENSE import Manager as sense_manager


if __name__ == '__main__':
    # Sense Setting
    s = sense_manager.SenseManager(port=PICO_port, baudrate=PICO_baudrate)
    s.send_data(pico_mode='nominal')

    while True:
        # Get sense data
        s.read_data()

        # print(type(s))
        # print(s)

        print(f"s.accel:\t\t\t{s.accel}")
        print(f"s.omega:\t\t\t{s.omega}")
        print(f"s.foot_contact [RIGHT_TOE, RIGHT_HEEL, LEFT_TOE, LEFT_HEEL]:\t{s.foot_contact}")
        
        time.sleep(1)
