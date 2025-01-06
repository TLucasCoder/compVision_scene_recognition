import os

files = []

for folder in os.scandir('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/features'):
    with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/' + folder.name + 'Job.slurm', 'w') as f:
        files.append(folder.name + 'Job.slurm')
        f.write("#!/bin/bash -l\n\n")
        f.write("#SBATCH --job-name=" + folder.name + "CLASSIFIER\n")
        f.write("#SBATCH --partition=batch\n")
        f.write("#SBATCH --cpus-per-task=40\n")
        f.write("#SBATCH --nodes=1\n")
        f.write("#SBATCH --mem=100G\n")
        f.write("#SBATCH --time=60:00:00\n")
        f.write("#SBATCH --output=" + folder.name + "CLASSIFIER.out\n")
        f.write("\n")
        f.write("cd ..\n")
        f.write("conda activate env\n")
        f.write("python classifier.py " + folder.name)

with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/submitAllJobs.sh', 'w') as f:
    f.write("#!/bin/bash\n")
    for file in files:
        f.write("\nsbatch " + file)
        
print("Files: " + str(len(files)))

# files.append(c + "PHOW" + str(nc) + str(ss) + "".join([str(i) for i in sc]) + "".join([str(i) for i in py]) + 'Job.slurm')
# with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/' + c + "PHOW" + str(nc) + str(ss) + ''.join([str(i) for i in sc]) + ''.join([str(i) for i in py]) + 'Job.slurm', 'w') as f:
#     f.write("#!/bin/bash -l\n\n")
#     f.write("#SBATCH --job-name=" + c + "PHOW" + str(nc) + str(ss) + ''.join([str(i) for i in sc]) + ''.join([str(i) for i in py]) + "\n")
#     f.write("#SBATCH --partition=batch\n")
#     f.write("#SBATCH --cpus-per-task=20\n")
#     f.write("#SBATCH --nodes=1\n")
#     f.write("#SBATCH --mem=60G\n")
#     f.write("#SBATCH --time=60:00:00\n")
#     f.write("\n")
#     f.write("cd ..\n")
#     f.write("conda activate env\n")
#     f.write("python main.py " + c + " " + str(nc) + " " + str(ss) + " " + ",".join([str(i) for i in sc]) + " " + ",".join([str(i) for i in py]))