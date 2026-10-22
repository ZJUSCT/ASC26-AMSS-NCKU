
##################################################################
##
## This file defines the commands used to build and run AMSS-NCKU
## Author: Xiaoqu
## 2025/01/24
##
##################################################################


import AMSS_NCKU_Input as input_data
import subprocess
import os
from pathlib import Path
import shutil
from tp_runtime_config import get_twopuncture_settings


##################################################################



##################################################################

## Compile the AMSS-NCKU main program ABE

def makefile_ABE():

    print(                                                        )
    print( " Compiling the AMSS-NCKU executable file ABE/ABEGPU " )
    print(                                                        )

    make_args = [
        f"USE_CUDA_MPI={os.environ.get('USE_CUDA_MPI', '0')}",
        f"CUDA_DIR={os.environ.get('CUDA_DIR', '')}",
        f"MPI_DIR={os.environ.get('MPI_DIR', '')}",
    ]
    make_prefix = "make " + " ".join(make_args) + " -j16"

    ## Build command
    if (input_data.GPU_Calculation == "no"):
        makefile_command  = make_prefix + " ABE"
    elif (input_data.GPU_Calculation == "yes"):
        makefile_command  = make_prefix + " ABEGPU"
    else:
        print( " CPU/GPU numerical calculation setting is wrong " )
        print(                                                    )
 
    ## Execute the command with subprocess.Popen and stream output
    makefile_process = subprocess.Popen(makefile_command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    ## Read and print output lines as they arrive
    for line in makefile_process.stdout:
        print(line, end='')  # stream output in real time

    ## Wait for the process to finish
    makefile_return_code = makefile_process.wait()
    if makefile_return_code != 0:
        raise subprocess.CalledProcessError(makefile_return_code, makefile_command)
        
    print(                                                                  )
    print( " Compilation of the AMSS-NCKU executable file ABE is finished " ) 
    print(                                                                  )
    
    return
        
##################################################################



##################################################################

## Compile the AMSS-NCKU TwoPuncture program TwoPunctureABE

def makefile_TwoPunctureABE(jobs=None):

    print(                                                            )
    print( " Compiling the AMSS-NCKU executable file TwoPunctureABE " )
    print(                                                            )
    
    tp_settings = get_twopuncture_settings(input_data)
    job_args = []
    if jobs is not None:
        if not isinstance(jobs, int) or jobs < 1:
            raise ValueError("TwoPuncture build jobs must be a positive integer")
        job_args = ["-j" + str(jobs)]
    needs_cuda = (tp_settings["backend"] == "cuda" or
                  tp_settings["spectral_backend"] == "cuda")
    cuda_binary = None
    if needs_cuda:
        # AMSS_NCKU_Program builds from a source copy, whose parent may not
        # contain tools/. Use the repository target and install its exact binary
        # in the current build directory, where the existing driver expects it.
        root = Path(__file__).resolve().parent
        build_dir = Path(os.environ.get("TP_BUILD_DIR") or root / "build" / "twopuncture")
        cuda_out = Path(os.environ.get("TP_CUDA_OUT_DIR") or build_dir / "cuda").resolve()
        cuda_binary = cuda_out / "TwoPunctureABE"
        makefile_command = [
            "make", *job_args, "-C", str(root / "AMSS_NCKU_source"), "TwoPunctureABE_cuda",
            "TP_CUDA_OUT_DIR=" + str(cuda_out), "TP_CUDA_TESTS=0",
        ]
    else:
        # Force this small CPU-only target to rebuild: a preceding CUDA build
        # may have installed a newer binary with incompatible feature macros.
        makefile_command = [
            "make", "-B", *job_args,
            f"USE_CUDA_MPI={os.environ.get('USE_CUDA_MPI', '0')}",
            f"CUDA_DIR={os.environ.get('CUDA_DIR', '')}",
            f"MPI_DIR={os.environ.get('MPI_DIR', '')}",
            f"MKL_DIR={os.environ.get('MKL_DIR', '')}",
            "TwoPunctureABE",
        ]

    ## Execute the command with subprocess.Popen and stream output
    makefile_process = subprocess.Popen(makefile_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    ## Read and print output lines as they arrive
    for line in makefile_process.stdout:
        print(line, end='')  # stream output in real time
        
    ## Wait for the process to finish
    makefile_return_code = makefile_process.wait()
    if makefile_return_code != 0:
        raise subprocess.CalledProcessError(makefile_return_code, makefile_command)
    if cuda_binary is not None:
        destination = Path.cwd() / "TwoPunctureABE"
        if cuda_binary != destination.resolve():
            shutil.copy2(cuda_binary, destination)
        
    print(                                                                             )
    print( " Compilation of the AMSS-NCKU executable file TwoPunctureABE is finished " )
    print(                                                                             )
    
    return
    
##################################################################



##################################################################

## Run the AMSS-NCKU main program ABE

def _read_hostfile_total_slots(path):
    """Parse OpenMPI ('host slots=N') or Intel MPI ('host:N') hostfile.
    Returns total rank count. Lines without explicit slot count count as 1."""
    total = 0
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if "slots=" in ln:
                total += int(ln.split("slots=", 1)[1].split()[0])
            elif ":" in ln:
                total += int(ln.rsplit(":", 1)[1])
            else:
                total += 1
    return total


def run_ABE():

    print(                                                      )
    print( " Running the AMSS-NCKU executable file ABE/ABEGPU " )
    print(                                                      )

    ## Multi-node branch: AMSS_HOSTFILE (OpenMPI format) triggers --hostfile/--prefix/--wdir.
    ## Without it, single-node behavior is preserved.
    hostfile     = os.environ.get("AMSS_HOSTFILE", "").strip()
    is_multinode = bool(hostfile) and os.path.isfile(hostfile)
    is_cuda_mpi  = os.environ.get("USE_CUDA_MPI", "0") == "1"

    ## Env vars to forward into MPI ranks. Multi-node ranks cross an ssh boundary
    ## and need explicit -x exports. Single-node CUDA-MPI (Open MPI) also
    ## benefits from -x, especially for UCX/CUDA settings. Single-node Intel MPI
    ## (the legacy CPU-only path) keeps the original minimal set to avoid
    ## introducing unknown-flag warnings from Hydra.
    weighted_vars = ("AMSS_RANK_WEIGHTS", "AMSS_WEIGHTED_PARTITION", "AMSS_FORCE_1D")
    if is_multinode or is_cuda_mpi:
        fwd_vars = weighted_vars + (
            "LD_LIBRARY_PATH", "PATH",
            "CUDA_HOME", "CUDA_DIR",
            "OMPI_MCA_opal_cuda_support",
            "UCX_TLS", "UCX_LOG_LEVEL",
            "AMSS_NO_IPC", "AMSS_SYNC_PIPELINED",
            "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
            "MPLBACKEND", "AMSS_PLOT_WORKERS",
            "USE_CUDA_MPI",
        )
    else:
        fwd_vars = weighted_vars
    fwd_flags = " ".join("-x " + v for v in fwd_vars if v in os.environ)

    if is_multinode:
        total_procs = _read_hostfile_total_slots(hostfile)
        mpi_dir     = os.environ.get("MPI_DIR", "")
        prefix_flag = f"--prefix {mpi_dir} " if mpi_dir else ""
        cwd         = os.getcwd()
        mpi_base    = (f"mpirun -np {total_procs} --hostfile {hostfile} "
                       f"{prefix_flag}--wdir {cwd} {fwd_flags} ")
        print( f" [multi-node] hostfile={hostfile}  total ranks={total_procs}" )
        print( f" [multi-node] wdir={cwd}" )
    else:
        mpi_base    = f"mpirun -np {input_data.MPI_processes} {fwd_flags} "

    if (input_data.GPU_Calculation == "no"):
        mpi_command         = mpi_base + "./ABE"
        mpi_command_outfile = "ABE_out.log"
    elif (input_data.GPU_Calculation == "yes"):
        mpi_command         = mpi_base + "./ABEGPU"
        mpi_command_outfile = "ABEGPU_out.log"
 
    ## Execute the MPI command and stream output
    mpi_process = subprocess.Popen(mpi_command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    ## Write ABE run output to file while printing to stdout
    with open(mpi_command_outfile, 'w') as file0:  
        ## Read and print output lines; also write each line to file
        for line in mpi_process.stdout:
            print(line, end='')  # stream output in real time
            file0.write(line)    # write the line to file
            file0.flush()        # flush to ensure each line is written immediately (optional)            
    file0.close()

    ## Wait for the process to finish
    mpi_return_code = mpi_process.wait()
    
    print(                                           )
    print( " The ABE/ABEGPU simulation is finished " ) 
    print(                                           )
    
    return

##################################################################



##################################################################

## Run the AMSS-NCKU TwoPuncture program TwoPunctureABE

def run_TwoPunctureABE():

    print(                                                          )
    print( " Running the AMSS-NCKU executable file TwoPunctureABE " ) 
    print(                                                          )
    
    ## Define the command to run
    TwoPuncture_command         = "./TwoPunctureABE"
    TwoPuncture_command_outfile = "TwoPunctureABE_out.log"

    ## Build subprocess environment: inherit current env and add OpenMP settings.
    ## OMP_NUM_THREADS must be set explicitly because subprocess.Popen with
    ## shell=True does not reliably inherit shell-level exports from run.sh.
    ## Priority: environment variable already set → fallback default of 16.
    tp_env = os.environ.copy()
    tp_omp_threads = int(tp_env.get("OMP_NUM_THREADS", 48))
    tp_env["OMP_NUM_THREADS"]  = str(tp_omp_threads)
    tp_env["KMP_AFFINITY"]     = "granularity=fine,scatter"
    print( f" [OpenMP] TwoPunctureABE will use {tp_omp_threads} OpenMP thread(s)" )

    ## Execute the command with subprocess.Popen and stream output
    TwoPuncture_process = subprocess.Popen(TwoPuncture_command, shell=True,
                                           env=tp_env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    ## Write TwoPunctureABE run output to file while printing to stdout
    with open(TwoPuncture_command_outfile, 'w') as file0:  
        ## Read and print output lines; also write each line to file
        for line in TwoPuncture_process.stdout:
            print(line, end='')  # stream output in real time
            file0.write(line)    # write the line to file
            file0.flush()        # flush to ensure each line is written immediately (optional)                 
    file0.close()

    ## Wait for the process to finish
    TwoPuncture_command_return_code = TwoPuncture_process.wait()
    if TwoPuncture_command_return_code != 0:
        raise subprocess.CalledProcessError(
            TwoPuncture_command_return_code, TwoPuncture_command)
    
    print(                                               )
    print( " The TwoPunctureABE simulation is finished " ) 
    print(                                               )
    
    return

##################################################################
    
