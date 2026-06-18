import os
import subprocess
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import platform

# Ορισμός σταθερών paths
executable = "/home/elenidra/backup/work/crsim-3.33/bin/crsim"
parameters_inp = "./PARAMETERS_MP10_PERC_BACKUP"

# Αναζήτηση wrfout αρχείων
def find_wrfout_files(parent_dir):
    wrfout_files = []
    for root, dirs, files in os.walk(parent_dir):
        for filename in files:
            if "wrfout" in filename:
                wrfout_path = os.path.join(root, filename)
                wrfout_files.append(wrfout_path)
    return wrfout_files[0:2]

# Εκτέλεση crsim
def run_crsim(wrfout_path, crsim_output_dir):
    crsim_filename = os.path.basename(wrfout_path).replace("wrfout", "crsimout")
    crsim_path = os.path.join(crsim_output_dir, crsim_filename)
    command = [executable, parameters_inp, wrfout_path, crsim_path]

    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True)
        return f"✅ SUCCESS: {wrfout_path}\n{result.stdout}"
    except subprocess.CalledProcessError as e:
        return f"❌ ERROR: {wrfout_path}\n{e.stderr}"

# Ειδοποίηση τέλους
def notify():
    if platform.system() == "Linux":
        os.system("echo -e '\a'")
    elif platform.system() == "Darwin":
        os.system("say 'Η εκτέλεση ολοκληρώθηκε'")
    elif platform.system() == "Windows":
        import winsound
        winsound.MessageBeep()

# Κύρια λειτουργία
def main():
    parser = argparse.ArgumentParser(description="Run CRSIM in parallel for all wrfout files.")
    parser.add_argument("wrf_model_dir", help="Path to WRF_MODEL directory")
    parser.add_argument("crsim_out_dir", help="Path to crsim_out output directory")
    parser.add_argument("--max-workers", type=int, default=4, help="Max number of parallel workers (default: 4)")
    parser.add_argument("--log-file", type=str, default="crsim_parallel_log.txt", help="Log file name (default: crsim_parallel_log.txt)")
    args = parser.parse_args()

    wrfout_files = find_wrfout_files(args.wrf_model_dir)
    os.makedirs(args.crsim_out_dir, exist_ok=True)

    with open(args.log_file, "w") as log:
        log.write(f"=== CRSIM PARALLEL EXECUTION LOG ({datetime.now()}) ===\n\n")

        with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(run_crsim, path, args.crsim_out_dir): path
                for path in wrfout_files
            }

            for future in as_completed(futures):
                output = future.result()
                print(output)
                log.write(output + "\n\n")

    print("🎉 Όλες οι διεργασίες ολοκληρώθηκαν!")
    notify()

if __name__ == "__main__":
    main()

