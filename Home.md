# Cilia Segmentation

## Member (Ordered by the last name alphabetically)
* Abolfazl Farahani (a.farahani@uga.edu)
* Jonathan Myers (submyers@uga.edu)
* Jiahao Xu (jiahaoxu@uga.edu

 ## Synopsis

 We provide approaches for finding cellular cilia from films using Tiramisu Convolutional Neural Networks (CNN) and Optical Flow Threshold techniques. Here we apply those techniques to existing data sets to evaluate their performance and provide tools for others to apply and continue expansion. These endeavors come as the second project in the Spring 2019 University of Georgia CSCI 8360 course Data Science Practicum.

## Outline

 Historians credit Antonie Philips van Leeuwenhoek for the September 1675 discovery of cilia [7]. While this served as a landmark organelle discovery, microscope limitations held back confident analysis for centuries; thereby leaving little incentive for continued research.
Despite the 20th century's rapid advances in techniques for cellular analysis, decades passed without provocative research discoveries, though functional understanding grew impressively. Advances in the 1990s found cilia provide intraciliary/intraflagellar transport (ITF), an operation by which material may be shared between cells [4]. Soon thereafter,
researchers discovered many instances where cilia ITF function correlated with genes and cellular function, including the Autosomal Recessive Polycystic Kidney Disease (ARPKD) linking hydromorphic allele with dramatic defects [6]. As cellular data continues rapid
growth, the opportunities to derive correlation patterns between cilia data and symptoms application show rising potential.
 The derivation of patterns by which one could predict potential events, with rational certainty, primarily comes from statistical modeling. The rapid advances in data science techniques have brought about many opportunities to derive cilia's applicability. Crossing the expanding data science technical abilities with advanced cellular understanding have, in part, lead to the challenge of this project: automatically deriving which sections of a video are cilia. With accurate identification of cilia regions, scientists will have more data for integration with other statistical models to broaden the scope of predicting cellular
function.
 As part of the Spring 2019 University of Georgia CSCI 8360 course, this project's scope is limited to a predefined set of cellular videos along with mask images signifying which areas should be classified as cilia and which should not (please look in the doc directory for a copy of the assignment). To achieve the goals presented in this assignment, that being to accurately predict which regions should be classified as cilia, we implemented Python scripts that use Tiramisu CNN and Optical Flow Threshold techniques. The following sections will discuss data and organization expected by our Python script, how to effectively execute our scripts and utility scripts that may be helpful with further experiments.

## Data Organization

 Being our course's second project assignment, it carries expectations regarding data we should expect and data we should generate. In this section, we discuss the intrinsic data structure and format of our software, and how the two methods both expect different
setup. We also built scripts that will allow you to get the data we used for the project along with another script (FormatImageData.py) that could translate the structure expected by Optical Flow into the structure expected by Tiramisu CNN.
 Dr. Shannon Quinn provides us with a data directory consisting of the following:

<p align="center">
[[https://github.com/abfarahani/Image-segmentation/blob/master/img/quinnDataOrg.png|alt=contact]]
</p>

 Our Optical Flow software expects users will give it a reference to a data directory that holds the files and subdirectories like the one above. If this is your first time working with our software, we would advise downloading a copy of the data we used to evaluate this model by executing the following command (bear in mind this process takes some time to full download all data):

```
$mvn -e -Dprism.order=sw exec:java -Dexec.mainClass="cs1302.gallery.GalleryDriver"
```

```
$ mkdir ~/cilia
$ mkdir ~/cilia/SetOne
$ python FormatImageData.py -s ~/cilia/SetOne -g gs://uga-dsp/project2 -o ~/cilia/OpticalFlowData
```
 In general, FormatImageData.py allows you to take image data (from a base directory that matches Quinn format), apply modifications to the images (like Gaussian Blur and Bilateral Filter), and send the new modified images to another base directory. This is a utility function that allows you to experiment with new ideas, see the Utility section below.
 Once you have a source directory, with files and subdirectories conforming to Quinnformat expectations, you could generate another source directory having format that will conform with the CNN expectations using the utility program BuildTiramisuData.py.
Tiramisu CNN expects something different because, being a Neural Network, you want to ensure the model does not overfit target training data by defining a validation set (the following image illustrates structural expectations):

 <p align="center">
[[https://github.com/abfarahani/Image-segmentation/blob/master/img/tiramisuDataOrg.png|alt=octocat]]
</p>

 Execution of the BuildTiramisuData.py will take the Quinn format data and generate data
ready for use in the Tiramisu CNN with the following command:

 ```
$ python BuildTiramisuData -r ~/cilia/SetOne -v 40 -s 1 -o ~/cilia/tiramisuData
```

 See more details about what the BuildTiramisuData script does in the Utilities section below. At this point, you have two directories with data conforming to formats expected by Tiramisu CNN and Optical Flow, so you're ready for the next section.
 ## Methods
 ### Optical Flow
This approach focuses on deriving the motion of objects between adjacent frames in a video.
Start by viewing a pixel at two points in time (i.e. on two frames) and formalize the pixels change with an equation <img src="https://latex.codecogs.com/svg.latex?I"> that compensates for the motion over time:
 <p align="center">
<img src="https://latex.codecogs.com/svg.latex?I(x,y,t)=I(x+\partial%20x,y+\partial%20y,t
\partial%20t)">
</p>
 where <img src="https://latex.codecogs.com/svg.latex?\partial%20x,%20\partial%20y
%20\text{and}%20\partial%20t"> signify the changes to <img src="https:/
latex.codecogs.com/svg.latex?x"> and <img src="https://latex.codecogs.com/svg.latex?y">
over the time range <img src="https://latex.codecogs.com/svg.latex?t">. We approximate
the equation above using a basic Taylor series of derivities over the two pixel dimensions
relative to time:
<p align="center">
<img src="https://latex.codecogs.com/svg.latex?f_x%20u+f_y%20v+f_t%20=0">
</p>
 where
 <p align="center">
<img src="https://latex.codecogs.com/svg.latex?f_x%20=\frac{\partial%20f}{\partial%20x}
%20f_y%20=\frac{\partial%20f}{\partial%20y}">
</p>
 <p align="center">
<img src="https://latex.codecogs.com/svg.latex?u=\frac{dx}{dt},%20v%20=\frac{dy}{dt}">
</p>
 At this point, the Lucas-Kanade method [5] (a form of regression) equations serve as a basis
for calculating the <img src="https://latex.codecogs.com/svg.latex?u"> and <img
src="https://latex.codecogs.com/svg.latex?v"> values
 <p align="center">
<img src="https://latex.codecogs.com/svg.latex?\begin{bmatrix}u\\v\end{bmatrix
=\begin{bmatrix}\sum_i%20f_{x_i}^{2}&\sum_i%20f_{x_i}f_{y_i}\\\sum_i%20f_{x_i}f_{y_i
&\sum_i%20f_{y_i}^2\end{bmatrix}^{\!\!-1}\begin{bmatrix}-\sum_i%20f_{x_i}f_{t_i}\\
\sum_i%20f_{y_i}f_{t_i}\end{bmatrix}">
</p>
 Gunnar Farneback [1] expanded the Lucas-Kanade method by limiting the score to a series
of two frame values to derive a two dimensional array with optical values for u and v. We
looked to the OpenCV enactment of this technique using the [calcOpticalFlowFarneback](
https://docs.opencv.org/3.4/dc/d6b
group__video__track.html#ga5d10ebbd59fe09c5f650289ec0ece5af) function. Visit the
website [OpenCV Optical Flow]( https://opencv-python-tutroals.readthedocs.io/en/latest
py_tutorials/py_video/py_lucas_kanade/py_lucas_kanade.html) website for further details
and examples of use.
 The Optical Flow software RunOpticalFlow.py builds a threshold by iterating over a range of
possible threshold values, evaluate each one, and finally, return the threshold the yielded
the best results. Evaluation of the threshold involves simply categorizing the values
predicted by the Farneback equation for each pixel. Together, the process looks at the
vectors correlated with each pixel and determines overall which cutoff value best reflects
the mask predictions. 
### Convolutional Neural Network (Tiramisu)
 In many respects, data science serves as the successful field for rapid algorithmic advances
due to the intrinsic diversity in approximation problems. To put things another way, the
many data analysis problems carry different expectations regarding accuracy, flexibility, and
scalability, meaning the number of cases for conditional optimization expands distinct
problems exponentially. One, of many, such adaptions from the University of Montreal [3] is
the One Hundred Layers Tiramisu model, an extension of the Densely Connected
Convolutional Networks (DenseNets) model [2]. 
 Simon Jegou's team introduced an upsampling path to the DenseNets model by selectively
taking information in the dense blocks that came from many high-resolution input filters to
produce higher density results during the upward processing. The following image
illustrates a DenseNet, with two new Transition Up blocks responsible for inverting the
density changes:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/TiramisuFlow.PNG
alt=octocat]]
</p>
 Simon Jegou supplies a Github copy of the program, but we found useful Github packages
from Brendan Fortuner (https://github.com/bfortuner/pytorch_tiramisu), Zujun Deng
(https://github.com/ZijunDeng/pytorch-semantic-segmentation), and Maulik Shah (https:/
github.com/whusym/Cilia-segmentation-pytorch-tiramisu). 
 In many respects, we followed a number of the standards that worked well in other studies,
but out real success came through modifying the images using many different techniques,
such as Clahe, Bilateral Filter, Gaussian Blur, and Video Stabilizing. As an illustration, the following image shows the performance of the Tiramisu CNN on training and validation
data without image modification:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img
accuracy_original_images.png|alt=octocat]]
</p>
 The same Tiramisu CNN process produced generally better results when applied to
processed images:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/imgaccuracy_preprocessed_images.png|alt=octocat]]
</p>
 Those images illustrate how the resulting CNNs produced greater prediction confidence
when working with processed images as opposed to the original images, and better IOU
results clearly reflected the positive influence of raised confidence. 
 ## Utilities
 As mentioned earlier, the script FormatImageData.py showed great importance for
improving the performance of the Tiramisu CNN and the script BuildTiramisuData.py is
helpful for organizing data before applying Tiramisu CNN. These are located in the utility
directory with other useful python scripts.
 While working on this project, there was a time when visualizing where things when wrong
felt potentially useful. The directory src/perlScripts contains a few Perl scripts that made
images using the OS X command "convert" (not sure where else this command is located).
The Perl script genHighlightVideo.pl would take the cell video, the mask png file, and our
prediction png file and generate a modified movie showing where our prediction and the
mask agreed and where they disagreed. Here's an example where the video on the left was
the original while the video on the right highlights the areas where the prediction and mask
agreed (pink), exclusive for mask (light blue), and exclusive for prediction (yellow).
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/testMovie.gif
alt=octocat]]
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/highVideo.gif
alt=octocat]]
</p>
 In other cases, mask and prediction had little to no agreement. For such circumstances, we
used the Perl script genCutVideo.pl to take the original movie and cut it into two movies:
one only including the mask areas and the other without the mask area. Here is an
example:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/testMovie2.gif
alt=octocat]]
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/maskCutMovie.gif
alt=octocat]]
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img/otherCutMovie.gif
alt=octocat]]</p>
 ## Other Ideas
 We also built scripts to derive the first four moments of each pixel over all one hundred
frames. While variance did show some occurrence is cilia regions, it was often found in
other regions. We also attempted to apply solve regression for the equation <img
src="https://latex.codecogs.com/svg.latex?c_1%20sin\(c_2%20x+c_3\)+c_4"> to see if the
optimal consistency would reflect regular motion in cilia regions. The results showed
variation in and out of cilia region, hinting they might not be very useful. We also noticed
that the motion in such areas resembled a pulse more than a wave, suggesting a more
complicated equation like <img src="https://latex.codecogs.com/svg.latex?c_0%20sin
(c_1%20x+c_2\)+c_3%20sin\(c_4%20x+c_5\)+c_6%20sin\(c_7%20x+c_8\)+c_9"> might have
greater applicability, but time demanded our priorities needed to continue down more
promising paths. 
 ## Future Work
 We found excitement in the notion that image modifications generated noticeable
improvements on performance, and we've only begun to look at techniques that reduce the
image as a whole base on the likelihood of events of interest. For example, the first two
images below show one example cellular video frame along with the mask file signifying
where cilia were found:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img
4aaac861e9b8f93669df8aa8bec8c0668675c108c6357c66c0b9b872ea6e165a_org.png
alt=octocat]]
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img
4aaac861e9b8f93669df8aa8bec8c0668675c108c6357c66c0b9b872ea6e165a.png
alt=octocat]]
</p>
 The following image shows the results of applying a reduce image technique to the original
frame:
 <p align="center">
[[https://github.com/dsp-uga/team-linden-p2/blob/develop/img
4aaac861e9b8f93669df8aa8bec8c0668675c108c6357c66c0b9b872ea6e165a_crp.png
alt=octocat]]
</p>
Although it isn't perfect yet, reducing the area to be considered in image could be quite
advantageous. A Tiramisu CNN trained on a complete data set with reduces variance in the
ratio between all pixels and those that should be labeled as cilia should be beneficial for
deriving a consistent approach, and this is only a start...
 ## Performance
 Executions of Optical Flow produced some of our initial results:
 * OpticalFlow, threshold = 50, IOU = 21.4
* OpticalFlow, threshold = 50, using the naive cilia expasion code (AccuracyBoosting.py),
IOU = 22.2
 Later execution of Tiramisu showed improving accuracy, leading to our final results:
 0. (p2_6.tar)
Optimizer: Adam
Input: origianl images, 5 images for each video
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]
Image Interpolation: Bilinear
Mask Interpolation: Nearest
Highest Validataion Accuracy: 0.78
 1. (p2_13.tar)
Optimizer: Adabound optimizer = adabound.AdaBound(model.parameters(), lr=LR,
weight_decay=1e-3)
Input: modofied images, 1 image for each video
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]
Image Interpolation: Bilinear
Mask Interpolation: Bilinear
Highest Validataion Accuracy after 60 epochs: 0.75 (Epoch 52)
Test IOU : 5.7
 2. (p2_14.tar)
Optimizer: Adabound optimizer = adabound.AdaBound(model.parameters(), lr=LR,
weight_decay=1e-4)
Input: modofied images
Test: modofied images
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]Image Interpolation: Bilinear
Mask Interpolation: Nearest
Highest Validataion Accuracy after 60 epochs: 0.75 (Epoch 45)
Test IOU : 28.9
 2. (p2_15.tar)
Optimizer: Adabound optimizer = adabound.AdaBound(model.parameters(), lr=LR,
weight_decay=1e-4)
Input: modofied images
Test: original images
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]
Image Interpolation: Bilinear
Mask Interpolation: Nearest
Highest Validataion Accuracy after 60 epochs: 0.75 (Epoch 45)
Test IOU : 28.4
 3. (p2.16.tar)
Optimizer: Adabound optimizer = adabound.AdaBound(model.parameters(), lr=LR,
weight_decay=1e-4)
Input: modofied images
Test: original images
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]
Image Interpolation: Bilinear
Mask Interpolation: Nearest
Highest Validataion Accuracy after 1000 epochs: 0.81 (Epoch 940)
Test IOU : 40.0
 3. (p2.17.tar)
Optimizer: Adabound optimizer = adabound.AdaBound(model.parameters(), lr=LR,
weight_decay=1e-4)
Input: modofied images
Test: modified images
RandomedCrop: [0.45, 1]
RandomedRatio: [0.5, 2]
Image Interpolation: Bilinear
Mask Interpolation: Nearest
Highest Validataion Accuracy after 1000 epochs: 0.81 (Epoch 940)
Test IOU : 40.0
 ## References [1] Gunnar Farneback, "Two-Frame Motion Estimation Based on Polynomial Expansion",
SCIA 2003: Image Analysis pp 363-370
 [2] Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger, "Densely
Connected Convolutional Networks", arXiv:1608.06993
 [3] Simon Jegou, Michal Drozdzal, David Vazquez, Adriana Romero1, and Yoshua Bengio1,
"The One Hundred Layers Tiramisu: Fully Convolutional DenseNets for Semantic
Segmentation", arXiv:1611.09326v3
 [4] K G Kozminski, P L Beech, J L Rosenbaum, "The Chlamydomonas kinesin-like protein
FLA10 is involved in motility associated with the flagellar membrane", J. Cell Bio., 1995;
131:1517-27
 [5] B Lucas, T Kanade, "An Iterative Image Registration Technique with Applications to
Stereo Vision.", In: Proc. Darpa IU Workshop. (1981) 121-130
 [6] J H Moyer, M J Lee-Tischler, H Y Kwon, J J Schrick, E D Avner, W E Sweeney, V L Godfrey, N L
Cacheiro, J E Wikinson, R P Woychik, "Candidate gene associated with a mutation causing
recessive polycystic kidney disease in mice", Science. 1994; 264:1329-33
 [7] Peter Satir, "Cilia: before and after", Satir Cilia (2017) 6:1
 ## Citations
 We really want to thank the works provided by others that gave us a starting point to build
from. We highly recommend other researchers to take a look at their work and give them
due credit as well.
 * OpenCV Optical Flow Farneback - https://docs.opencv.org/3.4/dc/d6b
group__video__track.html#ga5d10ebbd59fe09c5f650289ec0ece5af
* OpenCV Lucas-Kanade - https://opencv-python-tutroals.readthedocs.io/en/latest
py_tutorials/py_video/py_lucas_kanade/py_lucas_kanade.html
* Brendan Fortuner - https://github.com/bfortuner/pytorch_tiramisu
* Zujun Deng - https://github.com/ZijunDeng/pytorch-semantic-segmentation
* Maulik Shah - https://github.com/whusym/Cilia-segmentation-pytorch-tiramisu
 Specifically, many blocks of code in our package deserve exact credit:
 1. src/tiramisu/models/layers.py is taken from https://github.com/bfortuner
pytorch_tiramisu/blob/master/models/layers.py2. src/tiramisu/models/tiramisu.py is taken from https://github.com/bfortuner
pytorch_tiramisu/blob/master/models/tiramisu.py. We modified the dropout rate from 0.2
to 0.1
3. src/tiramisu/utils/training.py is taken from https://github.com/bfortuner
pytorch_tiramisu/blob/master/utils/training.py. We added a test image prediction function,
get_test_results
4. src/tiramisu/utils/diceloss.py is taken from https://discuss.pytorch.org/t/one-hot
encoding-with-autograd-dice-loss/9781/4 and https://github.com/kevinzakka/pytorch
goodies/blob/master/losses.py
5. src/tiramisu/utils/focalloss.py is taken from https://github.com/clcarwin
focal_loss_pytorch/blob/master/focalloss.py
6. src/tiramisu/models/dataset/joint_transform.py is taken from https://github.com
bfortuner/pytorch_tiramisu/blob/master/datasets/joint_transforms.py. We changed the rate
of randomized crop area from [0.08, 1] to [0.45, 1], and we changed the rate of the aspect
ratio from [3/4, 4/3] to [0.5, 2]
7. src/tiramisu/dataset/cilia.py is modified from https://github.com/bfortuner
pytorch_tiramisu/blob/master/datasets/camvid.py and https://github.com/whusym/Cilia
segmentation-pytorch-tiramisu/blob/master/datasets/getCilia.py
