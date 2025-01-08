classes = ['bedroom', 'Coast', 'Forest', 'Highway', 'industrial', 'Insidecity', 'kitchen', 'livingroom', 'Mountain', 'Office', 'OpenCountry', 'store', 'Street', 'Suburb', 'TallBuilding']
# n_clusters = [512, 1024, 2048]
# step_size = [4, 6, 8]
# scales = [[1.0, 0.8, 0.6, 0.4], [1.0, 0.5], [1.0, 0.5, 0.25]]
# pyramid_levels = [[1, 2, 4], [1, 2], [1]]

n_clusters = [64, 128]
step_size = [4]
scales = [[1.0, 0.75, 0.5, 0.25], [1.0]]
pyramid_levels = [[1], [1, 2, 4, 8]]

files = []

for nc in n_clusters:
    for ss in step_size:
        for sc in scales:
            for py in pyramid_levels:
                for c in classes:
                    files.append(c + "PHOW" + str(nc) + str(ss) + "".join([str(i) for i in sc]) + "".join([str(i) for i in py]) + 'Job.slurm')
                    with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/' + c + "PHOW" + str(nc) + str(ss) + ''.join([str(i) for i in sc]) + ''.join([str(i) for i in py]) + 'Job.slurm', 'w') as f:
                        f.write("#!/bin/bash -l\n\n")
                        f.write("#SBATCH --job-name=" + c + "PHOW" + str(nc) + str(ss) + ''.join([str(i) for i in sc]) + ''.join([str(i) for i in py]) + "\n")
                        f.write("#SBATCH --partition=batch\n")
                        f.write("#SBATCH --cpus-per-task=20\n")
                        f.write("#SBATCH --nodes=1\n")
                        f.write("#SBATCH --mem=60G\n")
                        f.write("#SBATCH --time=60:00:00\n")
                        f.write("\n")
                        f.write("cd ..\n")
                        f.write("conda activate env\n")
                        f.write("python main.py " + c + " " + str(nc) + " " + str(ss) + " " + ",".join([str(i) for i in sc]) + " " + ",".join([str(i) for i in py]))
                        
with open('/home/hypero/compVision/Comp3204-CW2/src/run3Classifier/jobsForIridis/submitAllJobs.sh', 'w') as f:
    f.write("#!/bin/bash\n")
    for file in files:
        f.write("\nsbatch " + file)
        
print("Files: " + str(len(files)))