classes = ['bedroom', 'Coast', 'Forest', 'Highway', 'industrial', 'Insidecity', 'kitchen', 'livingroom', 'Mountain', 'Office', 'OpenCountry', 'store', 'Street', 'Suburb', 'TallBuilding']
n_clusters = 1024
step_size = 8
scales = [0.5, 1, 2]
pyramid_levels = [1, 2, 4]

for c in classes:
    with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/' + c + 'Job.slurm', 'w') as f:
        f.write("#!/bin/bash -l\n\n")
        f.write("#SBATCH --job-name=" + c + "PHOW\n")
        f.write("#SBATCH --partition=batch\n")
        f.write("#SBATCH --cpus-per-task=6\n")
        f.write("#SBATCH --nodes=1\n")
        f.write("#SBATCH --mem=8G\n")
        f.write("#SBATCH --time=60:00:00\n")
        f.write("\n")
        f.write("cd ..\n")
        f.write("conda activate env\n")
        f.write("python main.py " + c + " " + str(n_clusters) + " " + str(step_size) + " " + ",".join([str(i) for i in scales]) + " " + ",".join([str(i) for i in pyramid_levels]))