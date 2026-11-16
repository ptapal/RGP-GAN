# RGP-GAN
Exploration of GAN for synthetic motor imagery data.

## Dataset description

A motor imagery movement experiment was conducted for left and right hands with 54 participants (25 females). Two participants were both-handed and two left-handed, and the other 50 participants were right-handed. The data was collected using BrainAmp system (62 Ag/AgCl active electrodes), with f_s=1000 Hz and standard_1005 montage.

Each trial began with a 3-second fixation cross at the center of the screen to prepare the participant for the task. Then a right or left arrow cue appeared, and the participant performed the imagery task of grasping with the corresponding hand for 4 seconds. After each trial the screen stayed blank for 6 seconds (± 1.5 seconds).

The experiment had training and test phases, each with 100 trials split evenly between left- and right-hand imagery. During the test phase, the fixation cross moved right or left on screen according to the real-time classifier output. Two sessions were recorded on different days.

More: https://gigadb.org/dataset/100788

## Preprocessing

Analogous to the manuscript entitled **Riemannian Geometry-Preserving Variational Autoencoder for MI-BCI Data Augmentation**. Files like `data_utils.py`, `riemannian_parallel_transport.py` and `spd_utils.py` were adopted from the corresponding repository.

## Vizualisaiton

`vizualizer.py` was adopted from the entitled manuscript.