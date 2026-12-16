#!usr/bin/env python
__author__    = "Westwood Robotics Corporation"
__email__     = "info@westwoodrobotics.io"
__copyright__ = "Copyright 2024 Westwood Robotics Corporation"
__date__      = "February 29, 2024"
__project__   = "BRUCE"
__version__   = "0.0.5"
__status__    = "Product"

'''
Create a shared memory segment for all threads to use
'''

import mmap
import posix_ipc
import numpy as np


class SHMEMSEG(object):
    def __init__(self, robot_name='robot_name', seg_name='seg_name', init=False):
        """
        robot_name: name of robot
        seg_name:   root name of the memory segment
        init:       indicate whether this instance will create the segment, or just connect to it
        """
        self.robot_name = robot_name
        self.seg_name   = seg_name
        self.initialize = init
        self.blocks     = []
        self.mem_addr   = None
        self.mem_lock   = None
        self.mem_size   = 0
        self.mem_data   = None
        self.mem_read   = None
        self.mem_dtype  = None
        self.mem_itemsize = 8
        self.block_index = []

    def add_block(self, name, data):
        """
        Given name and data (numpy array), the block will be added in the segment.
        """
        block = {'name': name,
                 'data': data,
                 'size': data.size * data.itemsize,
                 'shape': data.shape,
                 'midx': self.mem_size}
        self.mem_size += block['size']
        self.blocks.append(block)

    def update_segment(self):
        """
        Pack every block into the contiguous buffer that mirrors the segment.

        This used to rebuild the buffer with np.concatenate inside the loop,
        which copied the whole segment once per block.  For the estimator
        segment (60+ blocks) that turned every shared memory write into
        dozens of allocations and copies and kept the real-time loops behind
        schedule.  The buffer is now allocated once and filled block by block.
        """
        if self.mem_data is None:
            dtype = np.result_type(*[block['data'].dtype for block in self.blocks])
            self.mem_dtype    = dtype
            self.mem_itemsize = dtype.itemsize
            self.mem_data     = np.zeros((self.mem_size // self.mem_itemsize, 1), dtype=dtype)
            self._build_index()

        for block, idx0, idx1 in self.block_index:
            self.mem_data[idx0:idx1, 0] = block['data'].reshape(-1)

    def write_block(self, block, value):
        """
        Copy one block's value into the segment buffer.
        """
        idx0 = block['midx'] // self.mem_itemsize
        idx1 = idx0 + block['size'] // self.mem_itemsize
        self.mem_data[idx0:idx1, 0] = np.asarray(value).reshape(-1)

    def connect_segment(self):
        """
        Function that actually creates the memory block.
        """
        # Update the memory segment to get the total data size first!
        self.update_segment()

        # You can't mmap a size zero segment!
        if self.mem_size == 0:
            raise ValueError('You are trying to create an empty memory block! Please add blocks of memory!')

        # Path name to be used in /dev/shm
        path_name = self.robot_name + '_' + self.seg_name

        if self.initialize:
            try:
                # Close all shared memory if they already exist
                posix_ipc.unlink_shared_memory(path_name + '_mem')
                posix_ipc.unlink_semaphore(path_name + '_lock')
            except posix_ipc.ExistentialError:
                pass

            # Create handles for shared memory and semaphore
            mem = posix_ipc.SharedMemory(path_name + '_mem', posix_ipc.O_CREX, size=self.mem_size)
            self.mem_lock = posix_ipc.Semaphore(path_name + '_lock', posix_ipc.O_CREX, initial_value=1)

            self.initialize = False
        else:
            # Open handles for shared memory and semaphore
            mem = posix_ipc.SharedMemory(path_name + '_mem')
            self.mem_lock = posix_ipc.Semaphore(path_name + '_lock')

        self.mem_addr = mmap.mmap(mem.fd, mem.size)
        # Only the creator initializes the mutex; attaching must not release it.
        mem.close_fd()  # close the file descriptor

    def set(self, val, opt='all'):
        """
        Set the data to the shared memory.
        :param val: {name: data}
        :param opt: 'all'  if setting all blocks
                    'only' if setting given blocks (so need to get the latest data from shared memory first)
        """
        if opt == 'only':
            with self.mem_lock:
                self.mem_addr.seek(0)
                mem_seg = np.ndarray(shape=(self.mem_size//self.mem_itemsize, 1), buffer=self.mem_addr)
                # Refresh the segment buffer from shared memory, so that the
                # blocks this call does not touch keep the values another
                # thread wrote.  Copying the whole segment once is much
                # cheaper than re-reading every single block one by one.
                np.copyto(self.mem_data, mem_seg)
                for idx in range(len(self.blocks)):
                    if self.blocks[idx]['name'] in val:
                        self.blocks[idx]['data'] = val[self.blocks[idx]['name']]
                        self.write_block(self.blocks[idx], val[self.blocks[idx]['name']])
                self.mem_addr.seek(0)
                self.mem_addr.write(self.mem_data.data)
        elif opt == 'all':
            for idx in range(len(self.blocks)):
                if self.blocks[idx]['name'] in val:
                    self.blocks[idx]['data'] = val[self.blocks[idx]['name']]
            self.update_segment()
            with self.mem_lock:
                self.mem_addr.seek(0)
                self.mem_addr.write(self.mem_data.data)

    def get(self):
        """
        Get the data from the shared memory.

        The whole segment is copied in one shot while the lock is held and the
        per-block arrays are views into that copy.  Copying under the lock
        also removes the race that existed before, where the returned arrays
        pointed straight into the mapped memory and could change under the
        caller's feet once the lock had been released.
        """
        if self.mem_read is None:
            self.mem_read = np.zeros((self.mem_size // self.mem_itemsize, 1), dtype=self.mem_dtype)
            self._build_index()

        with self.mem_lock:
            self.mem_addr.seek(0)
            mem_seg = np.ndarray(shape=(self.mem_size//self.mem_itemsize, 1), buffer=self.mem_addr)
            np.copyto(self.mem_read, mem_seg)

        data = {}
        flat = self.mem_read.reshape(-1)
        for block, idx0, idx1 in self.block_index:
            block['data'] = flat[idx0:idx1].reshape(block['shape'])
            data[block['name']] = block['data']

        return data

    def _build_index(self):
        """
        Precompute the slice bounds of every block.

        The estimator segment holds more than 50 blocks and the control loops
        read it at 500 Hz, so the per-block index arithmetic is done once
        instead of on every access.
        """
        self.block_index = []
        for block in self.blocks:
            idx0 = block['midx'] // self.mem_itemsize
            idx1 = idx0 + block['size'] // self.mem_itemsize
            self.block_index.append((block, idx0, idx1))
