#!/bin/sh
# module load Miniconda3/24.7.1-0
# source activate pydafiV3
SENpy_location='/home/wajordan/SENpy'
executable_name='/home/wajordan/SENSEI_DEV/HO-dev/build-release/bin/SENSEI'
src_nml='/home/wajordan/tmp/sensei.nml'
src_grids='/home/wajordan/python_grids/grids/'
job_name='param-sweep'
output_dir='/home/wajordan/tmp/tmp/'
task_list_out=$output_dir'task_list.txt'
key_file=$output_dir'key_list.txt'
username='wajordan@vt.edu'
base_mem_size=1
array_throttle=1.0
grid_pattern='*'
case_pattern='*'

my_python_command=\
"import sys; sys.path.append('$SENpy_location'); \
from sensei_batch_run_helper \
import create_case_dirs_different_grids; \
create_case_dirs_different_grids( '$src_grids', '$src_nml', \
executable_name='$executable_name', \
job_name='$job_name', \
array_throttle=$array_throttle, \
base_mem_size=$base_mem_size, \
username='$username', \
dir='$output_dir', \
grid_pattern='$grid_pattern', \
case_pattern='$case_pattern', \
out_file_name='$task_list_out' \
)"

echo "$my_python_command"
python -c "$my_python_command"