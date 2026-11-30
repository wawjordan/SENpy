#!/bin/sh
module load Miniconda3/24.7.1-0
module load tecplot360/2023r2
source activate pydafiV3
SENpy_location='/home/wajordan/SENpy'
run_dir='/home/wajordan/SENSEI_CASES/parabola_test_param_sweep'
delete_original='False'
save_backups='False'
verbose='True'

my_python_command=\
"import sys; sys.path.append('$SENpy_location'); \
from sensei_batch_run_helper import convert_dat_files; \
convert_dat_files( '$run_dir', \
delete_original=$delete_original, \
save_backups=$save_backups, \
verbose=$verbose)"

echo "$my_python_command"
python3 -c "$my_python_command"