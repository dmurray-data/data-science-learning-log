# Learning Log — December 2, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed the remaining sections of Exercise 4 and progressed through Exercise 5 of Notebook 02, focusing on implementing convolution with configurable stride and padding, verifying numerical results against PyTorch, and introducing trainable convolutional layers.

This session represented an important transition from manually implementing convolution operations with NumPy to understanding how convolutional neural networks perform these operations using PyTorch.

### 1. Exercise 4D — Implementing Padding with NumPy

Explored how zero padding can be implemented programmatically to control image boundaries during convolution.

- Used `np.pad()` to add zeros around a two-dimensional image.
- Compared the dimensions of original and padded images.
- Applied convolution operations to padded image arrays.
- Examined how padding affects the spatial dimensions of output feature maps.
- Investigated how padded values influence convolution results near image boundaries.
- Compared convolution outputs generated with and without padding.

This exercise reinforced the relationship between padding, kernel dimensions, and the spatial information retained during convolution.

### 2. Exercise 4E — Combining Stride and Padding

Extended the custom NumPy convolution implementation to support configurable stride and padding parameters.

- Updated the `convolve2d()` function to accept `stride` and `padding` arguments.
- Implemented dynamic output dimension calculations using both parameters.
- Added input validation for stride, padding, and image dimensions.
- Used `np.pad()` to prepare images before applying convolution.
- Modified kernel positioning to account for stride.
- Tested multiple combinations of stride and padding.
- Compared how different configurations affected feature map dimensions.

Reviewed the generalized output dimension formula for dilation 1:

\[
H_{out}=\left\lfloor\frac{H_{in}+2P-K_H}{S}\right\rfloor+1
\]

\[
W_{out}=\left\lfloor\frac{W_{in}+2P-K_W}{S}\right\rfloor+1
\]

This exercise demonstrated how convolution operations can be made more flexible and reusable by parameterizing the behavior of the kernel.

### 3. Exercise 4F — Verification Against PyTorch

Compared the custom NumPy convolution implementation with PyTorch's optimized convolution operation.

- Converted NumPy image arrays into PyTorch tensors.
- Added batch and channel dimensions using `unsqueeze()`.
- Used `torch.nn.functional.conv2d()` to perform convolution.
- Specified matching stride and padding parameters.
- Converted PyTorch results back into NumPy arrays for comparison.
- Used `np.allclose()` to verify numerical agreement between implementations.
- Reinforced the relationship between manually implemented cross-correlation and PyTorch convolution operations.

This exercise helped establish confidence in the mathematical correctness of the custom implementation.

### 4. Exercise 5 — Introduction to PyTorch Convolutional Layers

Progressed into working with PyTorch's `torch.nn.Conv2d`, transitioning from manually specified convolution kernels to convolutional layers that can learn their weights during neural-network training.

Explored the following concepts:

- The purpose of `nn.Conv2d` in convolutional neural networks.
- How convolutional layers process image tensors.
- The relationship between input channels, output channels, and filters.
- How kernel size, stride, and padding influence layer behavior.
- The distinction between fixed convolution kernels and trainable convolutional weights.
- How convolutional layers produce feature maps that can be processed by subsequent neural-network layers.

This section introduced the foundation for constructing convolutional neural networks capable of learning visual features directly from satellite imagery.

## Skills Practiced

- Zero padding using NumPy
- Configurable convolution functions
- Dynamic feature map dimension calculations
- Combining stride and padding
- Python function parameter validation
- NumPy-to-PyTorch tensor conversion
- Using `torch.nn.functional.conv2d()`
- Numerical implementation verification
- Comparing NumPy and PyTorch results
- Understanding trainable convolutional layers
- Working with convolutional layer parameters

## Key Takeaways

Stride and padding provide control over the spatial dimensions of convolution outputs.

Stride determines how far a kernel moves between positions, while padding adds pixels around image boundaries before convolution.

A reusable convolution function can incorporate both parameters while dynamically calculating output dimensions.

Comparing a custom implementation against an established framework such as PyTorch provides a useful method for validating numerical algorithms.

PyTorch's `nn.Conv2d` builds upon these convolution operations by introducing trainable weights that can be updated through backpropagation.

This represents an important distinction between traditional image filtering and deep learning: rather than relying exclusively on manually designed filters, convolutional neural networks learn filters that help solve a particular prediction task.

## Connection to Previous Work

Earlier sections of Notebook 02 introduced convolution mathematics, kernel movement, edge detection, image smoothing, and reusable NumPy implementations.

Today's work completed the transition from basic convolution calculations to more flexible implementations incorporating stride and padding.

The introduction of `nn.Conv2d` also connected directly to Project 01, where I explored neural-network training, optimization, autograd, and backpropagation.

The same optimization principles used to train fully connected neural networks can also be used to learn convolutional filter weights.

## Relevance to Satellite Image Classification

Understanding trainable convolutional layers is essential for developing a CNN capable of classifying EuroSAT satellite imagery.

Convolutional layers can learn filters that respond to spatial characteristics such as:

- Roads and transportation networks.
- Agricultural field boundaries.
- Forest textures.
- Waterways and coastlines.
- Residential and industrial structures.

As multiple convolutional layers are combined, networks can learn increasingly complex representations that support image classification.

Stride and padding will also help control feature map dimensions and computational requirements throughout the network.

## Next Steps

1. Begin Exercise 6: Visualizing Feature Maps.
2. Examine the outputs generated by convolutional layers.
3. Investigate how different filters respond to image patterns.
4. Visualize feature maps using Matplotlib.
5. Continue exploring how CNNs extract spatial information.
6. Progress toward Exercise 7: Multiple Channels and Filters.
7. Prepare for GPU-accelerated convolution experiments.

## Session Summary

Completed Exercises 4D, 4E, 4F, and 5 of Notebook 02, progressing from configurable NumPy convolution operations to PyTorch convolutional layers.

Strengthened my understanding of stride, padding, feature map dimensions, and numerical verification while beginning to explore trainable convolutional filters.

This session marked an important advancement toward implementing convolutional neural networks for satellite image classification.

**Current milestone:** Notebook 02 — Exercises 1–5 completed.

**Next milestone:** Exercise 6 — Visualizing Feature Maps.

# Learning Log — December 4, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercises 6A and 6B of Notebook 02, focusing on understanding convolutional feature maps and creating synthetic images for investigating how convolutional filters respond to spatial patterns.

This session built upon previous work with convolution operations, stride, padding, and PyTorch's `nn.Conv2d`, preparing for more advanced experiments involving feature map visualization.

### 1. Exercise 6A — Understanding Feature Maps

Explored how convolutional layers generate feature maps and how the number of filters influences the dimensions of their output tensors.

- Reviewed the PyTorch image tensor format `(N, C, H, W)`.
- Examined how convolutional filters transform input images into feature maps.
- Investigated the relationship between input channels, output channels, and the number of filters.
- Studied how a convolutional layer with multiple filters generates multiple feature maps.
- Examined the output dimensions of a convolutional layer configured with four filters, a 3 × 3 kernel, and padding of 1.
- Reinforced the distinction between spatial dimensions and channel dimensions.

For example, a convolutional layer configured as:

```python
nn.Conv2d(
    in_channels=1,
    out_channels=4,
    kernel_size=3,
    padding=1,
    bias=False
)
```

Processes an input tensor of shape:

\[
(1,1,64,64)
\]

And produces an output tensor of shape:

\[
(1,4,64,64)
\]

This demonstrated how multiple convolutional filters can extract different representations from the same image while preserving spatial dimensions.

### 2. Exercise 6B — Creating a Synthetic Test Image

Created a synthetic grayscale image containing simple geometric structures to support future convolution experiments.

- Initialized a 64 × 64 NumPy array using `np.zeros()`.
- Used the `float32` data type to represent pixel intensities.
- Created a vertical white bar through NumPy array slicing.
- Added a horizontal white bar intersecting the vertical structure.
- Produced a cross-shaped image containing clearly defined boundaries.
- Inspected the image dimensions and pixel intensity range.
- Visualized the resulting image using Matplotlib.

The synthetic image contains pixel values between 0 and 1, representing black and white regions.

The geometric structure provides distinct horizontal and vertical edges that can be used to evaluate different convolutional filters.

### 3. Preparing for Feature Map Visualization

Established the conceptual and practical foundation for investigating how convolutional filters respond to different spatial structures.

The synthetic image created during this session will be used in subsequent exercises to compare vertical-edge detection, horizontal-edge detection, and image smoothing.

Because the image contains known geometric patterns, it will be easier to interpret the responses produced by each filter.

## Skills Practiced

- Understanding convolutional feature maps
- Interpreting PyTorch tensor dimensions
- Understanding input and output channels
- Examining `nn.Conv2d` layer configurations
- NumPy array initialization
- Multidimensional array slicing
- Creating synthetic grayscale images
- Working with floating-point pixel values
- Matplotlib image visualization
- Designing controlled experiments for computer vision

## Key Takeaways

A feature map represents the response of a convolutional filter to different spatial regions of an input image.

A convolutional layer can contain multiple filters, each producing a separate output channel.

The number of output channels is determined by the number of filters in the layer.

Padding can preserve an image's spatial dimensions while allowing multiple feature maps to be generated.

Synthetic images containing simple geometric shapes provide a controlled way to investigate filter behavior because the locations and orientations of their visual features are already known.

Understanding the relationship between convolutional filters and feature maps is essential for interpreting how convolutional neural networks extract information from images.

## Connection to Previous Work

Previous exercises in Notebook 02 introduced convolution mathematics, reusable NumPy convolution functions, edge detection, stride, padding, and PyTorch convolutional layers.

Today's work built upon these concepts by focusing on the interpretation of convolutional outputs rather than only their numerical calculation.

The synthetic image generation also reinforced skills developed during Notebook 01, including NumPy array manipulation, pixel representation, and image visualization.

This progression provides a foundation for understanding how CNNs use collections of learned filters to identify visual patterns.

## Relevance to Satellite Image Classification

Feature maps will play an important role when developing convolutional neural networks for the EuroSAT dataset.

Satellite images contain spatial patterns such as roads, agricultural fields, waterways, forests, and residential structures.

Convolutional filters can learn to respond to different visual characteristics within these images.

Understanding how feature maps are generated and interpreted will help explain how a CNN transforms raw satellite imagery into useful representations for land-use classification.

## Next Steps

1. Begin Exercise 6C: Applying Convolutional Filters with PyTorch.
2. Define vertical-edge, horizontal-edge, and blur kernels.
3. Convert the synthetic NumPy image into a PyTorch tensor.
4. Prepare convolution kernel tensors with the required dimensions.
5. Apply the filters using `torch.nn.functional.conv2d()`.
6. Visualize and interpret the resulting feature maps in Exercise 6D.
7. Continue toward investigating ReLU activation and multiple-filter convolutional layers.

## Session Summary

Completed Exercises 6A and 6B of Notebook 02, developing an understanding of convolutional feature maps and creating a synthetic grayscale image containing horizontal and vertical structures.

Strengthened my understanding of PyTorch convolutional layer configurations, output tensor dimensions, and controlled image generation.

These exercises establish the foundation for visualizing how different convolutional filters respond to image features.

**Current milestone:** Notebook 02 — Exercises 6A and 6B completed.

**Next milestone:** Exercise 6C — Applying Convolutional Filters with PyTorch.

# Learning Log — December 5, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 6C of Notebook 02, focusing on defining convolutional filters using PyTorch and preparing image and kernel tensors for convolution operations.

This session built upon Exercises 6A and 6B, where I explored the relationship between convolutional filters and feature maps and created a synthetic grayscale image containing horizontal and vertical geometric structures.

### 1. Defining Convolutional Filters

Created three convolutional kernels using PyTorch tensors, each designed to emphasize different characteristics of an image.

- Defined a 3 × 3 vertical-edge detection kernel.
- Defined a 3 × 3 horizontal-edge detection kernel.
- Created a 3 × 3 averaging kernel for image smoothing.
- Used `torch.tensor()` to define manually specified filter weights.
- Used `torch.ones()` to construct the averaging kernel.
- Examined how different numerical weight arrangements determine the behavior of convolutional filters.

The vertical-edge kernel responds to horizontal changes in pixel intensity, while the horizontal-edge kernel responds to vertical changes.

The averaging kernel computes the mean intensity within a local neighborhood, producing a smoothing effect.

### 2. Preparing Image Data for PyTorch Convolution

Converted the synthetic grayscale image created in Exercise 6B into a PyTorch tensor suitable for convolution.

- Used `torch.from_numpy()` to convert the NumPy image into a tensor.
- Applied `unsqueeze()` to introduce batch and channel dimensions.
- Reviewed the `(N, C, H, W)` tensor convention.
- Verified that the resulting image tensor had shape `(1, 1, 64, 64)`.

This reinforced the importance of correctly organizing image dimensions before supplying data to convolutional operations.

### 3. Preparing Convolution Kernel Tensors

Explored the tensor dimensions required by PyTorch's `torch.nn.functional.conv2d()` operation.

- Reviewed the convolution weight tensor format `(C_out, C_in, K_H, K_W)`.
- Used `unsqueeze()` to add output-channel and input-channel dimensions to the manually created kernels.
- Converted the original 3 × 3 kernel matrices into four-dimensional weight tensors.
- Verified that each kernel had shape `(1, 1, 3, 3)`.
- Reinforced the relationship between convolutional filters, input channels, and output feature maps.

This exercise demonstrated how PyTorch organizes convolutional filter weights and why their dimensions must match the input data.

## Skills Practiced

- Defining convolutional kernels using PyTorch
- Working with `torch.tensor()` and `torch.ones()`
- Designing vertical- and horizontal-edge detection filters
- Constructing averaging filters
- Converting NumPy arrays into PyTorch tensors
- Manipulating tensor dimensions using `unsqueeze()`
- Understanding four-dimensional image tensors
- Understanding convolution weight tensor dimensions
- Preparing image and kernel data for `F.conv2d()`

## Key Takeaways

Convolutional filters are numerical matrices whose weights determine how they respond to local image patterns.

Different arrangements of positive, negative, and zero weights allow filters to emphasize different spatial characteristics.

PyTorch convolution operations require image tensors in the format `(N, C, H, W)`.

Convolution weight tensors use the format `(C_out, C_in, K_H, K_W)` for ordinary, ungrouped convolutions.

For a single grayscale image and a single 3 × 3 filter, the image tensor has shape `(1, 1, 64, 64)`, while the weight tensor has shape `(1, 1, 3, 3)`.

Understanding these dimensional requirements is essential for constructing and debugging convolutional neural networks.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, PyTorch tensors, and tensor dimension manipulation.

Earlier exercises in Notebook 02 explored convolution mathematics, manual implementations, stride, padding, and feature map generation.

Today's work combined these concepts by preparing image tensors and convolutional filters for use with PyTorch's optimized convolution operations.

This also reinforced tensor manipulation skills developed during Project 01, where PyTorch was used to construct and train neural networks for tabular prediction.

## Relevance to Satellite Image Classification

The ability to create and configure convolutional filters is foundational to developing CNNs for EuroSAT satellite imagery.

Satellite images contain visual features such as field boundaries, roads, waterways, building structures, and vegetation patterns.

Convolutional filters can emphasize different spatial characteristics within these images.

Although the filters created during this exercise were manually specified, future CNN architectures will learn filter weights automatically through backpropagation and gradient-based optimization.

Understanding the structure of convolutional weight tensors will also be important when moving from grayscale images to RGB satellite imagery containing three input channels.

## Next Steps

1. Begin Exercise 6D: Generating and Visualizing Feature Maps.
2. Apply the prepared filters using `torch.nn.functional.conv2d()`.
3. Compare vertical-edge, horizontal-edge, and blurred feature maps.
4. Examine how positive and negative filter responses appear in visualizations.
5. Investigate ReLU activation in Exercise 6E.
6. Continue toward combining multiple filters within a single convolutional layer.

## Session Summary

Completed Exercise 6C of Notebook 02, defining three convolutional kernels and preparing image and weight tensors for PyTorch convolution operations.

Strengthened my understanding of convolutional filter construction, tensor dimensionality, and the relationship between input channels, output channels, and kernel dimensions.

**Current milestone:** Notebook 02 — Exercises 6A, 6B, and 6C completed.

**Next milestone:** Exercise 6D — Generating and Visualizing Feature Maps.

# Learning Log — December 6, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 6D of Notebook 02, focusing on generating convolutional feature maps using PyTorch and visualizing how different filters respond to spatial patterns in an image.

This session built upon Exercise 6C, where I defined vertical-edge, horizontal-edge, and averaging kernels and prepared the corresponding image and weight tensors.

### 1. Generating Feature Maps with PyTorch

Applied the previously defined convolutional kernels to a synthetic grayscale image containing intersecting horizontal and vertical bars.

- Used `torch.nn.functional.conv2d()` to perform convolution operations.
- Applied the vertical-edge detection kernel.
- Applied the horizontal-edge detection kernel.
- Applied the averaging kernel to produce a smoothed image.
- Used `padding=1` to preserve the spatial dimensions of the input.
- Used `torch.no_grad()` to disable gradient tracking during the experiments.
- Inspected the resulting feature map dimensions.

Confirmed the expected tensor structure:

- Input image: `(1, 1, 64, 64)`
- Vertical-edge output: `(1, 1, 64, 64)`
- Horizontal-edge output: `(1, 1, 64, 64)`
- Blur output: `(1, 1, 64, 64)`

This demonstrated how different kernels can transform the same input image while preserving its spatial dimensions.

### 2. Visualizing Convolutional Feature Maps

Used Matplotlib to compare the original image with its filtered representations.

- Created side-by-side visualizations using `plt.subplots()`.
- Converted feature map tensors into two-dimensional arrays using `.squeeze().numpy()`.
- Displayed the original image alongside the vertical-edge, horizontal-edge, and blurred outputs.
- Examined how different filters emphasize different spatial characteristics.
- Compared the visual appearance of edge-detection and smoothing operations.

The exercise helped connect numerical convolution operations with their visual results.

### 3. Investigating Positive and Negative Filter Responses

Explored how edge-detection kernels generate both positive and negative values depending on the direction of intensity changes.

- Examined the signed outputs of convolutional edge-detection filters.
- Used `np.abs()` to determine the maximum absolute response magnitude.
- Applied Matplotlib's `coolwarm` color map to distinguish positive and negative responses.
- Set symmetric visualization limits using `vmin` and `vmax`.
- Added color bars to interpret the numerical magnitude and sign of filter responses.

This demonstrated why visualization settings are important when interpreting feature maps.

A grayscale display can show the relative strength of responses, but a diverging color map makes it easier to distinguish between positive and negative values.

## Skills Practiced

- PyTorch functional convolution using `F.conv2d()`
- Applying manually specified convolution kernels
- Using `torch.no_grad()`
- Understanding convolution output dimensions
- Feature map visualization with Matplotlib
- Extracting arrays from PyTorch tensors
- Creating comparative subplot visualizations
- Interpreting positive and negative convolution responses
- Using diverging color maps
- Configuring color scales and color bars

## Key Takeaways

Convolutional feature maps represent how different spatial regions of an image respond to a particular filter.

Vertical-edge detection kernels emphasize horizontal changes in pixel intensity, while horizontal-edge detection kernels emphasize vertical changes.

Averaging kernels smooth local variations by combining neighboring pixel values.

Convolutional feature maps can contain both positive and negative values, particularly when using edge-detection filters.

The sign of an edge response can provide information about the direction of an intensity transition.

Using symmetric color scales and diverging color maps provides a clearer visualization of signed convolution outputs.

Padding can preserve spatial dimensions when applying appropriately sized kernels with a stride of 1.

## Connection to Previous Work

Earlier exercises in Notebook 02 introduced convolution mathematics, manual NumPy implementations, image filtering, stride, padding, and PyTorch convolutional layers.

Exercise 6C established how to create filter weights and prepare image tensors for convolution.

Today's exercise combined those concepts by generating and visualizing feature maps using PyTorch.

This also reinforced image visualization techniques introduced in Notebook 01 and tensor manipulation skills developed during Project 01.

## Relevance to Satellite Image Classification

Feature map visualization will be useful when interpreting convolutional neural networks trained on EuroSAT satellite imagery.

Satellite images contain a variety of spatial characteristics, including roads, agricultural boundaries, waterways, vegetation textures, and building structures.

Convolutional filters can respond to these patterns, allowing CNNs to construct representations useful for distinguishing different land-use categories.

Understanding how to inspect and visualize feature maps will also support later work involving model interpretation and explainability.

## Next Steps

1. Begin Exercise 6E: Understanding ReLU Activation.
2. Investigate how ReLU transforms positive and negative convolution outputs.
3. Apply `torch.nn.functional.relu()` to an existing feature map.
4. Compare feature maps before and after activation.
5. Explore why nonlinear activation functions are important in neural networks.
6. Continue to Exercise 6F: Combining Multiple Filters in a Single Convolutional Layer.
7. Prepare for the final feature map experiment in Exercise 6G.

## Session Summary

Completed Exercise 6D of Notebook 02, generating convolutional feature maps with PyTorch and visualizing the effects of edge-detection and smoothing filters.

Developed practical experience interpreting positive and negative filter responses and using visualization techniques to understand spatial information extracted from images.

**Current milestone:** Notebook 02 — Exercises 6A through 6D completed.

**Next milestone:** Exercise 6E — Understanding ReLU Activation.

# Learning Log — December 7, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 6E of Notebook 02, focusing on understanding the Rectified Linear Unit (ReLU) activation function and investigating how it transforms convolutional feature maps.

This session built upon Exercise 6D, where I generated and visualized feature maps using vertical-edge, horizontal-edge, and averaging filters.

The primary objective was to understand how nonlinear activation functions influence the information passed between layers in convolutional neural networks.

### 1. Understanding ReLU Activation

Explored the mathematical definition and behavior of the Rectified Linear Unit activation function.

ReLU is defined as:

\[
\operatorname{ReLU}(x)=\max(0,x)
\]

This operation replaces negative values with zero while preserving positive values.

- Reviewed the mathematical definition of ReLU.
- Examined how ReLU transforms positive and negative numerical values.
- Investigated why convolutional neural networks commonly apply activation functions after convolution.
- Explored the importance of nonlinearity in neural-network architectures.
- Connected ReLU activation to concepts previously studied during Project 01.

ReLU allows neural networks to represent nonlinear relationships that cannot be captured by simply stacking linear transformations.

### 2. Applying ReLU to Convolutional Feature Maps

Used PyTorch to apply ReLU activation to a feature map generated by the vertical-edge detection kernel.

- Used `torch.nn.functional.relu()` to transform an existing feature map.
- Examined feature map values before and after activation.
- Used `.min()` and `.max()` to inspect the numerical range of the output.
- Used `.item()` to extract scalar values from PyTorch tensors.
- Observed how negative convolution responses were replaced with zero.
- Confirmed that positive convolution responses remained unchanged.

This demonstrated how activation functions transform the numerical information generated by convolutional filters.

### 3. Visualizing Feature Maps Before and After ReLU

Used Matplotlib to compare the original convolutional feature map with its ReLU-activated representation.

- Created side-by-side visualizations using `plt.subplots()`.
- Displayed the original vertical-edge feature map.
- Displayed the feature map after applying ReLU.
- Compared how the activation function affected positive and negative responses.
- Investigated how removing negative responses changes the representation of image features.

The experiment demonstrated that ReLU retains positive filter responses while suppressing negative responses.

For the vertical-edge detection kernel, this means one direction of intensity transition remains visible while the opposite direction is removed.

### 4. Understanding Nonlinearity in CNNs

Investigated why nonlinear activation functions are essential to deep-learning architectures.

Convolution is a linear operation with respect to its input when the filter weights are fixed and no bias is included. Adding a bias produces an affine transformation.

Without nonlinear activation functions, a sequence of ordinary convolutional layers would remain an affine transformation of the input.

ReLU introduces nonlinearity, allowing neural networks to learn more complex relationships between input images and target classifications.

This is particularly important when multiple convolutional layers are combined to extract increasingly sophisticated visual features.

## Skills Practiced

- Understanding activation functions
- Mathematical interpretation of ReLU
- Using `torch.nn.functional.relu()`
- Manipulating convolutional feature maps
- Inspecting tensor minimum and maximum values
- Comparing pre-activation and post-activation outputs
- Matplotlib feature map visualization
- Understanding nonlinear transformations
- Interpreting signed convolution responses
- Connecting convolution operations to neural-network architectures

## Key Takeaways

ReLU is a nonlinear activation function that replaces negative input values with zero while preserving positive values.

Applying ReLU to a convolutional feature map changes which filter responses are retained.

For edge-detection filters, positive and negative responses can represent opposite directions of intensity transitions.

ReLU suppresses negative responses, which changes the information passed to subsequent network layers.

Nonlinear activation functions are essential for allowing deep neural networks to represent complex nonlinear relationships.

Although ReLU is widely used in convolutional neural networks, it is not necessarily beneficial in every individual filtering operation. Its usefulness depends on the architecture and the learning task.

## Connection to Previous Work

Exercise 6D introduced the generation and visualization of feature maps containing positive and negative convolution responses.

Today's exercise extended this work by applying a nonlinear transformation to those feature maps.

This also reinforced material from Project 01, where activation functions were used in fully connected neural networks for tabular prediction.

The fundamental role of nonlinear activation functions remains the same across both architectures.

However, in computer vision, activation functions operate on multidimensional feature maps containing spatial information.

Understanding this distinction provides an important foundation for constructing convolutional neural networks.

## Relevance to Satellite Image Classification

ReLU activation will be an important component of the CNN architectures developed later in Project 02.

Satellite images contain complex spatial characteristics, including roads, agricultural fields, vegetation, waterways, and building structures.

Convolutional layers can learn filters that respond to these characteristics, while nonlinear activation functions help the network combine learned representations into increasingly complex patterns.

These operations will form the foundation of the CNN baseline used for EuroSAT land-use classification.

## Next Steps

1. Begin Exercise 6F: Comparing Multiple Filters in One Convolutional Layer.
2. Create an `nn.Conv2d` layer with multiple output channels.
3. Examine the structure of convolutional weight tensors.
4. Assign manually specified filters to a convolutional layer.
5. Generate multiple feature maps using a single forward pass.
6. Visualize the resulting feature maps.
7. Complete Exercise 6G by applying the same filters to a different synthetic image.

## Session Summary

Completed Exercise 6E of Notebook 02, investigating the ReLU activation function and its effect on convolutional feature maps.

Developed a stronger understanding of how nonlinear activation functions transform convolution responses and why they are important when constructing deep neural networks.

This session connected previous experience with neural-network activation functions to their application in computer vision.

**Current milestone:** Notebook 02 — Exercises 6A through 6E completed.

**Next milestone:** Exercise 6F — Combining Multiple Filters in a Single Convolutional Layer.

# Learning Log — December 8, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 6F of Notebook 02, focusing on combining multiple convolutional filters within a single PyTorch convolutional layer.

This session built upon previous exercises involving feature map generation, visualization, and ReLU activation. The primary objective was to understand how convolutional layers process an input image using multiple filters simultaneously and how those filters are organized within a layer's weight tensor.

### 1. Creating a Convolutional Layer with Multiple Filters

Created a convolutional layer using PyTorch's `nn.Conv2d` to process a grayscale image with three different filters.

- Initialized an `nn.Conv2d` layer with one input channel and three output channels.
- Configured the layer with a 3 × 3 kernel, stride of 1, and padding of 1.
- Disabled the bias parameter to focus on the convolutional weights.
- Examined the layer configuration and its relationship to the input image.
- Reinforced the distinction between input channels and output channels.

The layer was configured as follows:

```python
conv_layer = nn.Conv2d(
    in_channels=1,
    out_channels=3,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)
```

This configuration allows the layer to generate three feature maps from a single grayscale input image.

### 2. Understanding Convolutional Weight Tensor Dimensions

Investigated how PyTorch organizes multiple convolutional filters within a single layer.

- Used `conv_layer.weight.shape` to inspect the layer's weight tensor.
- Examined the four-dimensional weight tensor format.
- Reviewed how the number of output channels determines the number of filters.
- Reinforced the relationship between kernel dimensions and convolutional weight organization.

The weight tensor had the following shape:

\[
(3,1,3,3)
\]

For an ordinary, ungrouped convolution, the dimensions represent:

\[
(C_{out},C_{in},K_H,K_W)
\]

Where:

- \(C_{out}=3\): Number of output channels.
- \(C_{in}=1\): Number of input channels.
- \(K_H=3\): Kernel height.
- \(K_W=3\): Kernel width.

This demonstrated how a convolutional layer stores multiple filters in a single parameter tensor.

### 3. Assigning Manually Specified Filters

Replaced the layer's randomly initialized weights with the filters developed in previous exercises.

- Assigned a vertical-edge detection kernel to the first filter.
- Assigned a horizontal-edge detection kernel to the second filter.
- Assigned an averaging kernel to the third filter.
- Used `torch.no_grad()` to modify the convolutional weights without tracking the assignments for automatic differentiation.
- Investigated how manually controlling filter weights allows the resulting feature maps to be interpreted.

This experiment provided a controlled demonstration of how individual filters can be combined within a single convolutional layer.

### 4. Generating Multiple Feature Maps

Applied the configured convolutional layer to the synthetic grayscale image created earlier in Notebook 02.

- Performed a forward pass using `conv_layer(image_tensor)`.
- Used `torch.no_grad()` because the experiment did not require gradient calculations.
- Examined the resulting output tensor dimensions.
- Confirmed that a single convolutional layer generated three feature maps.

The input tensor had shape:

\[
(1,1,64,64)
\]

The output tensor had shape:

\[
\boxed{(1,3,64,64)}
\]

This demonstrated that one input image can be transformed into multiple feature representations during a single forward pass.

### 5. Visualizing Multiple Feature Maps

Used Matplotlib to inspect the three output feature maps generated by the convolutional layer.

- Created a figure containing three subplots.
- Extracted individual feature maps from the output tensor.
- Visualized the vertical-edge response.
- Visualized the horizontal-edge response.
- Visualized the blurred image.
- Compared how the different filters emphasized distinct characteristics of the same input.

This reinforced the relationship between individual convolutional filters and their corresponding output channels.

## Skills Practiced

- Configuring PyTorch `nn.Conv2d` layers
- Understanding multiple output channels
- Inspecting convolutional weight tensors
- Interpreting `(C_out, C_in, K_H, K_W)` dimensions
- Manually assigning convolutional weights
- Using `torch.no_grad()` for parameter modifications
- Performing convolutional forward passes
- Generating multiple feature maps simultaneously
- Extracting individual output channels
- Visualizing convolutional feature maps with Matplotlib

## Key Takeaways

A single convolutional layer can contain multiple filters, each producing a separate output feature map.

The number of output channels determines how many feature maps the layer generates for each input image.

For ordinary convolutional layers, PyTorch organizes filter weights using the dimensions:

\[
(C_{out},C_{in},K_H,K_W)
\]

Multiple filters can process the same input image during a single forward pass, producing different representations of its spatial characteristics.

Manually assigning filter weights makes it possible to investigate the behavior of specific kernels before introducing automatically learned filters.

In a trained convolutional neural network, the filter weights are generally learned through backpropagation and gradient-based optimization rather than specified manually.

## Connection to Previous Work

Earlier exercises in Notebook 02 introduced the mathematical foundations of convolution, manual NumPy implementations, stride, padding, and individual feature map generation.

Exercise 6E explored how ReLU activation modifies convolution responses by introducing nonlinearity.

Today's exercise extended these concepts by combining several filters into a single convolutional layer.

This also reinforced material from Project 01, particularly PyTorch module construction, parameter tensors, forward passes, and automatic differentiation.

The primary difference is that convolutional layers produce spatial feature maps rather than the feature vectors commonly used in fully connected networks.

## Relevance to Satellite Image Classification

Combining multiple convolutional filters within a single layer is fundamental to the CNN architectures that will eventually be developed for EuroSAT satellite imagery.

Satellite images contain different visual characteristics, including:

- Roads and transportation networks.
- Agricultural field boundaries.
- Forest textures and vegetation patterns.
- Rivers and other bodies of water.
- Residential and industrial structures.

Different learned filters can respond to distinct characteristics of these images.

By generating multiple feature maps, convolutional layers provide richer representations that subsequent layers can combine to support land-use classification.

Understanding the organization of convolutional weights and output channels will be particularly important when transitioning from grayscale images to RGB satellite imagery.

## Next Steps

1. Begin Exercise 6G: Final Feature Map Experiment.
2. Create a second synthetic image containing a diagonal structure.
3. Apply the existing convolutional layer to the new image.
4. Compare the responses produced by the same filters on different inputs.
5. Investigate how vertical- and horizontal-edge filters respond to diagonal boundaries.
6. Complete Exercise 6 and document the results.
7. Begin Exercise 7: Multiple Input Channels and Filters.

## Session Summary

Completed Exercise 6F of Notebook 02, configuring a PyTorch convolutional layer containing three manually specified filters and generating multiple feature maps during a single forward pass.

Strengthened my understanding of convolutional layer architecture, weight tensor dimensions, output channels, and feature map visualization.

This session represented an important progression from applying individual convolutional filters to understanding how multiple filters operate together within a single convolutional layer.

**Current milestone:** Notebook 02 — Exercises 6A through 6F completed.

**Next milestone:** Exercise 6G — Applying the Same Filters to a Different Synthetic Image.

# Learning Log — December 9, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress — Exercise 6 Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 6G of Notebook 02, focusing on investigating how previously defined convolutional filters respond to a new synthetic image containing diagonal structures.

This session marked the completion of Exercise 6, which covered feature map generation, visualization, ReLU activation, and the use of multiple filters within a single convolutional layer.

### 1. Exercise 6G — Creating a Diagonal Test Image

Created a new synthetic grayscale image containing a diagonal white band to investigate how convolutional filters respond to different spatial patterns.

- Initialized a 64 × 64 NumPy array using `np.zeros()`.
- Used nested loops to construct a diagonal band of white pixels.
- Applied conditional indexing to ensure pixel coordinates remained within image boundaries.
- Used `float32` to represent pixel intensity values.
- Visualized the resulting image using Matplotlib.
- Compared the diagonal structure with the horizontal and vertical bars used in previous exercises.

This provided a controlled test image with a different geometric structure while maintaining the same dimensions and pixel intensity range.

### 2. Preparing the Image for Convolution

Converted the diagonal image into a PyTorch tensor suitable for processing by the previously configured convolutional layer.

- Used `torch.from_numpy()` to convert the image into a tensor.
- Applied `unsqueeze()` to add batch and channel dimensions.
- Verified the input tensor shape of `(1, 1, 64, 64)`.
- Reinforced the importance of maintaining consistent input tensor dimensions.

This demonstrated how different images can be supplied to the same convolutional layer without modifying its architecture.

### 3. Applying Existing Filters to a New Image

Applied the convolutional layer developed during Exercise 6F to the diagonal image.

- Reused the existing `nn.Conv2d` layer containing three manually specified filters.
- Applied the vertical-edge, horizontal-edge, and averaging filters during a single forward pass.
- Used `torch.no_grad()` to perform inference without tracking gradients.
- Generated three feature maps from the new input image.
- Investigated how changing the input affects convolutional responses while keeping the filter weights unchanged.

This experiment demonstrated that convolutional filters respond to local spatial patterns rather than being restricted to a particular image or fixed pixel location.

### 4. Visualizing and Comparing Feature Maps

Used Matplotlib to visualize the original diagonal image alongside the three feature maps.

- Created side-by-side visualizations using `plt.subplots()`.
- Extracted individual feature maps from the output tensor.
- Examined the vertical-edge response to the diagonal structure.
- Examined the horizontal-edge response to the same structure.
- Compared these results with the smoothed output produced by the averaging filter.
- Investigated why both horizontal- and vertical-edge filters can respond to diagonal boundaries.

The experiment illustrated that diagonal edges contain intensity changes in both horizontal and vertical directions.

Consequently, filters designed to detect horizontal or vertical changes can both produce responses to diagonal structures.

### 5. Understanding Filter Generalization

Explored how convolutional filters can be reused across different input images.

The same collection of filters was applied to two distinct synthetic images: one containing intersecting horizontal and vertical bars, and another containing a diagonal band.

This reinforced several important concepts:

- Convolutional filters operate on local neighborhoods.
- Filter responses depend on the spatial characteristics of the input.
- The same filter can respond to similar patterns appearing at different locations.
- Different filters can provide complementary information about the same image.
- Multiple feature maps allow a convolutional layer to represent different aspects of an input simultaneously.

These principles form part of the foundation for understanding how CNNs learn useful visual representations.

## Skills Practiced

- Synthetic image generation using NumPy
- Nested loops and conditional indexing
- Creating diagonal geometric structures
- Converting NumPy images into PyTorch tensors
- Managing batch and channel dimensions
- Reusing configured convolutional layers
- Performing inference using `torch.no_grad()`
- Extracting and visualizing multiple feature maps
- Interpreting directional edge responses
- Comparing convolution outputs across different inputs

## Key Takeaways

Convolutional filters are reusable mathematical operations that respond to spatial patterns within an image.

The same convolutional layer can process different input images without changing its filter weights or architecture.

Vertical- and horizontal-edge detection filters can both respond to diagonal structures because diagonal boundaries contain intensity changes along both spatial axes.

Averaging filters produce smoothed representations by combining neighboring pixel intensities rather than emphasizing directional changes.

Multiple filters within a single convolutional layer can capture complementary characteristics of an image.

Understanding how filter responses vary across inputs is important for interpreting convolutional neural networks and their learned representations.

## Exercise 6 — Overall Accomplishments

With Exercise 6G completed, I have finished all seven sections of Exercise 6.

The completed material includes:

1. **6A:** Understanding convolutional feature maps.
2. **6B:** Creating synthetic images with known spatial structures.
3. **6C:** Defining convolutional filters using PyTorch.
4. **6D:** Generating and visualizing feature maps.
5. **6E:** Investigating ReLU activation.
6. **6F:** Combining multiple filters within a single convolutional layer.
7. **6G:** Applying existing filters to new image structures.

Collectively, these exercises strengthened my understanding of how convolutional layers transform raw image data into multiple feature representations.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, tensor dimensions, normalization, and GPU processing.

Earlier sections of Notebook 02 covered convolution mathematics, reusable NumPy implementations, edge detection, stride, padding, and PyTorch convolutional layers.

Exercise 6 brought these concepts together through practical feature map generation and visualization.

This work also reinforced concepts from Project 01, including PyTorch modules, tensor manipulation, forward passes, and nonlinear activation functions.

The primary advancement has been applying these concepts to spatially structured image data rather than tabular features.

## Relevance to Satellite Image Classification

Convolutional feature extraction will be central to developing deep-learning models for the EuroSAT dataset.

Satellite images contain complex visual characteristics, including agricultural field patterns, road boundaries, forest textures, waterways, and urban structures.

A CNN can learn collections of filters that respond to different spatial patterns within these images.

Combining the outputs of multiple filters allows deeper network layers to construct increasingly informative representations for classification.

The ability to visualize and interpret feature maps will also support later experiments involving model explainability and error analysis.

## Next Steps

1. Begin Exercise 7: Multiple Input Channels and Filters.
2. Investigate how convolutional layers process RGB images containing three channels.
3. Examine convolution weight tensor dimensions for multichannel inputs.
4. Understand how individual filters combine information across input channels.
5. Generate multiple output feature maps from RGB images.
6. Continue toward Exercise 8: GPU-Accelerated Convolution.
7. Prepare for the development of the first CNN baseline for EuroSAT satellite classification.

## Session Summary

Completed Exercise 6G of Notebook 02, applying previously defined convolutional filters to a synthetic diagonal image and visualizing the resulting feature maps.

Investigated how the same filters respond to different geometric structures and reinforced the importance of multiple feature representations in convolutional neural networks.

Successfully completed all sections of Exercise 6, establishing a foundation for understanding more advanced convolutional architectures.

**Current milestone:** Notebook 02 — Exercises 1–6 completed.

**Next milestone:** Exercise 7 — Multiple Input Channels and Filters.

# Learning Log — December 10, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercises 7A and 7B of Notebook 02, focusing on understanding multichannel convolution and creating synthetic RGB images for use in PyTorch convolutional neural networks.

This session marked the transition from processing single-channel grayscale images to understanding how convolutional layers handle images containing multiple color channels.

### 1. Exercise 7A — Understanding Multichannel Convolution

Explored how convolutional neural networks process RGB images containing three input channels.

- Reviewed the PyTorch image tensor format `(N, C, H, W)`.
- Examined the difference between grayscale and RGB image tensors.
- Investigated how a convolutional filter contains a separate kernel for each input channel.
- Studied how channel-specific convolution responses are summed to generate a single output feature map.
- Examined the relationship between input channels, output filters, and output feature maps.
- Reviewed the four-dimensional weight tensor structure used by `nn.Conv2d`.

For an ordinary convolutional layer, the weight tensor uses the format:

\[
(C_{out}, C_{in}, K_H, K_W)
\]

For example, a convolutional layer configured with three input channels, four output filters, and 3 × 3 kernels has a weight tensor of shape:

\[
(4,3,3,3)
\]

This demonstrated that the number of input channels does not determine the number of output feature maps. Instead, the number of output filters determines the output-channel count.

### 2. Exercise 7B — Creating a Synthetic RGB Image

Created a synthetic RGB image containing different geometric patterns in each color channel.

- Initialized a 64 × 64 × 3 NumPy array using `np.zeros()`.
- Used `float32` to represent normalized pixel intensity values.
- Created a vertical bar in the red channel.
- Created a horizontal bar in the green channel.
- Created a square in the blue channel.
- Used multidimensional NumPy slicing to manipulate individual image channels.
- Visualized the RGB image and its three channels using Matplotlib.

This experiment produced a controlled image containing separate spatial patterns in each color channel, providing a useful test case for multichannel convolution.

### 3. Converting RGB Images to PyTorch Tensors

Prepared the synthetic RGB image for processing with PyTorch.

- Converted the NumPy image into a PyTorch tensor using `torch.from_numpy()`.
- Used `permute(2, 0, 1)` to rearrange the image from channel-last to channel-first format.
- Added a batch dimension using `unsqueeze(0)`.
- Verified the resulting four-dimensional tensor shape.

The original NumPy image had shape:

\[
(64,64,3)
\]

After conversion and dimension manipulation, the PyTorch tensor had shape:

\[
\boxed{(1,3,64,64)}
\]

This reinforced the importance of correctly organizing image tensors before supplying them to convolutional layers.

## Skills Practiced

- Understanding multichannel convolution
- Working with RGB image data
- Interpreting convolutional weight tensor dimensions
- Understanding input and output channels
- Creating synthetic images using NumPy
- Multidimensional array slicing
- Manipulating individual RGB channels
- Visualizing images with Matplotlib
- Converting NumPy arrays to PyTorch tensors
- Rearranging tensor dimensions using `permute()`
- Adding batch dimensions using `unsqueeze()`

## Key Takeaways

RGB images contain three color channels representing red, green, and blue intensity values.

In an ordinary multichannel convolution, each output filter contains a separate kernel for every input channel.

The channel-specific convolution results are summed to produce one output feature map, with an optional bias added afterward.

The number of output filters determines how many output feature maps a convolutional layer generates.

PyTorch convolutional layers expect image tensors organized in the `(N, C, H, W)` format.

Synthetic RGB images containing known patterns provide a controlled way to investigate how convolutional filters combine information across multiple input channels.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, tensor manipulation, normalization, and GPU processing.

Earlier sections of Notebook 02 focused on convolution mathematics, manual NumPy implementations, edge detection, padding, stride, ReLU activation, and feature map visualization.

Exercises 7A and 7B extended this foundation by introducing convolution operations involving multiple input channels.

This also reinforced tensor manipulation skills developed during Project 01, where PyTorch was used for neural-network training and evaluation.

The primary advancement was understanding how convolutional layers combine spatial information across separate color channels.

## Relevance to Satellite Image Classification

Multichannel convolution is essential for developing CNN architectures capable of processing EuroSAT RGB satellite imagery.

Satellite images contain color and spatial information that can help distinguish different land-use categories, including forests, agricultural fields, waterways, highways, and residential areas.

By learning separate kernel weights for each input channel, convolutional filters can combine color information with spatial patterns.

This allows CNNs to develop representations that are more informative than those obtained by examining individual channels independently.

The synthetic RGB image created during this session will support upcoming experiments investigating how different channel-specific kernels contribute to a single feature map.

## Next Steps

1. Begin Exercise 7C: Applying a Multichannel Convolution.
2. Create an `nn.Conv2d` layer with three input channels and one output filter.
3. Define separate convolution kernels for the red, green, and blue channels.
4. Assign manually specified weights to the convolutional layer.
5. Apply the layer to the synthetic RGB image.
6. Verify the resulting output tensor dimensions.
7. Continue to Exercise 7D to visualize individual channel contributions.

## Session Summary

Completed Exercises 7A and 7B of Notebook 02, developing an understanding of multichannel convolution and creating a synthetic RGB image containing distinct spatial patterns in each color channel.

Strengthened my understanding of convolutional weight tensor dimensions, input and output channels, RGB image manipulation, and PyTorch tensor formatting.

This session established the foundation for investigating how convolutional layers combine information across multiple image channels.

**Current milestone:** Notebook 02 — Exercises 7A and 7B completed.

**Next milestone:** Exercise 7C — Applying a Multichannel Convolution.

# Learning Log — December 11, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 7C of Notebook 02, focusing on implementing multichannel convolution using PyTorch and understanding how separate RGB input channels contribute to a single output feature map.

This session built upon Exercises 7A and 7B, where I explored the mathematical foundations of multichannel convolution and created a synthetic RGB image containing distinct geometric patterns in each color channel.

### 1. Creating a Multichannel Convolutional Layer

Configured a PyTorch convolutional layer capable of processing three input channels and producing one output feature map.

- Created an `nn.Conv2d` layer with three input channels.
- Configured one output channel using `out_channels=1`.
- Selected a 3 × 3 kernel with stride 1 and padding 1.
- Disabled bias to focus on the contributions from convolutional weights.
- Examined the layer configuration and weight tensor dimensions.

The convolutional layer was configured as:

```python
conv_layer = nn.Conv2d(
    in_channels=3,
    out_channels=1,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)
```

The resulting weight tensor had shape:

\[
(1,3,3,3)
\]

This demonstrated that a single output filter contains a separate 3 × 3 kernel for each of the three input channels.

### 2. Defining Channel-Specific Convolution Kernels

Created three manually specified kernels designed to process different spatial patterns within the RGB channels.

- Defined a vertical-edge detection kernel for the red channel.
- Defined a horizontal-edge detection kernel for the green channel.
- Created a 3 × 3 averaging kernel for the blue channel.
- Used `torch.tensor()` and `torch.ones()` to construct the filters.
- Reviewed how each kernel emphasizes different characteristics of its corresponding input channel.

The experiment demonstrated how a multichannel filter can combine different types of spatial information within a single convolutional operation.

### 3. Assigning Convolutional Weights

Manually replaced the convolutional layer's initialized weights with the three channel-specific kernels.

- Used `torch.no_grad()` to modify parameters without recording the assignments for gradient computation.
- Assigned the vertical-edge kernel to the red input channel.
- Assigned the horizontal-edge kernel to the green input channel.
- Assigned the averaging kernel to the blue input channel.
- Examined the indexing structure used to access individual kernels within the weight tensor.

The assignments followed the structure:

```python
conv_layer.weight[0, 0] = red_kernel
conv_layer.weight[0, 1] = green_kernel
conv_layer.weight[0, 2] = blue_kernel
```

This reinforced the relationship between output filters, input channels, and individual convolution kernel weights.

### 4. Performing Multichannel Convolution

Applied the configured convolutional layer to the synthetic RGB image created in Exercise 7B.

- Performed a forward pass using `conv_layer(rgb_tensor)`.
- Used `torch.no_grad()` because the experiment did not require gradient calculations.
- Examined the input and output tensor dimensions.
- Investigated how the convolutional layer combines information from the three RGB channels.

The input tensor had shape:

\[
(1,3,64,64)
\]

The output tensor had shape:

\[
\boxed{(1,1,64,64)}
\]

This confirmed that a convolutional layer can process three input channels while generating only one output feature map.

## Skills Practiced

- Configuring multichannel convolutional layers using `nn.Conv2d`
- Understanding input and output channel relationships
- Inspecting convolutional weight tensor dimensions
- Designing channel-specific convolution kernels
- Manually assigning PyTorch layer weights
- Using `torch.no_grad()` for parameter manipulation
- Performing convolutional forward passes
- Interpreting multidimensional tensor shapes
- Understanding RGB channel contributions
- Applying fixed filters to synthetic image data

## Key Takeaways

A convolutional layer can process multiple input channels while producing a different number of output channels.

For an ordinary convolution, each output filter contains one kernel for every input channel.

The convolution responses from these channel-specific kernels are summed to produce one output feature map, with an optional bias added afterward.

The number of output feature maps is determined by `out_channels`, not by the number of input channels.

Manually assigning convolutional weights provides a controlled way to understand multichannel convolution before working with learned filters.

PyTorch automatically performs the channel-specific convolution operations and combines their results during the forward pass.

## Connection to Previous Work

Exercise 7A introduced the mathematical principles of multichannel convolution, while Exercise 7B established a synthetic RGB image containing known spatial structures.

Today's exercise applied those concepts by implementing a multichannel convolutional layer and assigning different kernels to individual input channels.

This also extended the work completed in Exercise 6F, where multiple convolutional filters were applied to a single grayscale input channel.

The distinction between these two configurations is important:

- Exercise 6F: One input channel and multiple output filters.
- Exercise 7C: Multiple input channels and one output filter.

Together, these exercises demonstrate how convolutional layers can vary independently in their number of input and output channels.

## Relevance to Satellite Image Classification

Multichannel convolution will be essential when developing convolutional neural networks for the EuroSAT dataset.

EuroSAT RGB images contain three channels of color information that can help distinguish land-use categories.

Convolutional filters can learn to combine information from these channels while detecting spatial patterns such as field boundaries, roads, waterways, vegetation, and built environments.

Understanding how channel-specific kernels contribute to output feature maps provides the foundation for constructing CNN architectures capable of learning meaningful representations from satellite images.

## Next Steps

1. Begin Exercise 7D: Visualizing Individual Channel Contributions.
2. Apply the red, green, and blue kernels separately using `torch.nn.functional.conv2d()`.
3. Examine the feature map generated by each input channel.
4. Sum the channel-specific responses manually.
5. Verify that their sum matches the output from the multichannel convolutional layer.
6. Visualize the individual responses and combined feature map.
7. Continue to Exercise 7E: Multiple Output Filters and Parameter Counts.

## Session Summary

Completed Exercise 7C of Notebook 02, implementing a multichannel convolutional layer that processes RGB images using separate channel-specific kernels.

Developed practical experience configuring `nn.Conv2d`, inspecting convolution weight dimensions, assigning filter weights, and performing forward passes with multichannel image tensors.

This session established an important connection between the mathematics of multichannel convolution and its implementation in PyTorch.

**Current milestone:** Notebook 02 — Exercises 7A, 7B, and 7C completed.

**Next milestone:** Exercise 7D — Visualizing Individual Channel Contributions.

# Learning Log — December 11, 2026 (Additional Session)

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 7D of Notebook 02, focusing on calculating and visualizing the individual contributions of RGB input channels during multichannel convolution.

This session extended Exercise 7C, where I configured a convolutional layer with three input channels and one output filter, assigning different kernels to the red, green, and blue channels.

The primary objective was to demonstrate how PyTorch combines separate channel-specific convolution responses into a single output feature map.

### 1. Calculating Individual Channel Responses

Used PyTorch's functional convolution operation to process each RGB input channel independently.

- Extracted individual red, green, and blue channels from the synthetic RGB image tensor.
- Applied the previously defined vertical-edge detection kernel to the red channel.
- Applied the horizontal-edge detection kernel to the green channel.
- Applied the averaging kernel to the blue channel.
- Used `torch.nn.functional.conv2d()` to calculate the separate convolution responses.
- Applied padding of 1 to preserve spatial dimensions.
- Used `torch.no_grad()` to perform calculations without tracking gradients.

Each operation produced an output tensor with shape:

\[
(1,1,64,64)
\]

This demonstrated that the contribution of each input channel can be calculated and examined independently.

### 2. Combining Channel-Specific Feature Maps

Investigated how separate convolution responses are combined to produce a single output feature map.

- Added the red, green, and blue convolution responses elementwise.
- Examined the shape of the combined feature map.
- Compared the manually combined result with the output generated by the multichannel `nn.Conv2d` layer in Exercise 7C.
- Used `torch.allclose()` to verify numerical agreement between the two implementations.

The relationship can be expressed as:

\[
Y=X_R\star K_R+X_G\star K_G+X_B\star K_B
\]

Where:

- \(X_R,X_G,X_B\) represent the individual RGB input channels.
- \(K_R,K_G,K_B\) represent their corresponding convolution kernels.
- \(\star\) represents the cross-correlation operation used by PyTorch convolutional layers.
- \(Y\) represents the combined output feature map.

Because the convolutional layer was configured without a bias parameter, the channel responses could be summed directly.

This exercise demonstrated the mathematical equivalence between independently calculating channel responses and performing a multichannel convolution using PyTorch.

### 3. Visualizing Individual Channel Contributions

Used Matplotlib to compare the three channel-specific feature maps with the combined output.

- Created a four-panel visualization using `plt.subplots()`.
- Displayed the red-channel convolution response.
- Displayed the green-channel convolution response.
- Displayed the blue-channel convolution response.
- Displayed the combined feature map.
- Used the `coolwarm` color map to distinguish positive and negative convolution responses.
- Applied consistent visualization limits to support comparison.

The visualizations demonstrated how different channel-specific kernels contribute distinct spatial information to the final feature map.

### 4. Understanding Multichannel Feature Extraction

Explored how convolutional layers combine information across multiple image channels.

The red-channel kernel emphasized vertical-edge responses, while the green-channel kernel emphasized horizontal-edge responses.

The blue-channel averaging kernel contributed smoothed intensity information.

By summing these responses, the convolutional layer generated a feature map containing information from all three input channels.

This experiment provided a more detailed understanding of how convolutional neural networks combine color and spatial information during feature extraction.

## Skills Practiced

- Extracting individual channels from PyTorch image tensors
- Using `torch.nn.functional.conv2d()`
- Applying channel-specific convolution kernels
- Managing convolution input and weight dimensions
- Elementwise addition of feature maps
- Verifying numerical equivalence with `torch.allclose()`
- Visualizing multichannel convolution responses
- Using Matplotlib's diverging color maps
- Interpreting positive and negative filter responses
- Understanding multichannel feature extraction

## Key Takeaways

A multichannel convolution can be understood as the sum of convolution responses calculated independently for each input channel, followed by an optional bias addition.

Each output filter contains a separate kernel for every input channel in an ordinary convolutional layer.

The kernels can emphasize different characteristics of their respective input channels.

PyTorch automatically combines these channel-specific responses when performing a multichannel convolution.

Manually calculating and summing the responses provides a useful method for understanding and validating the underlying mathematical operation.

Visualizing the individual contributions reveals how separate sources of image information combine to form a single feature representation.

## Connection to Previous Work

Exercise 7C introduced a convolutional layer containing three input channels and one output filter.

Today's exercise expanded that implementation by examining the contribution of each input channel separately.

Earlier exercises in Notebook 02 introduced convolution mathematics, feature map visualization, edge detection, padding, and PyTorch convolutional layers.

This session combined those concepts to demonstrate how convolution operates across multiple channels.

It also reinforced numerical verification techniques previously used in both Project 01 and earlier sections of Project 02.

## Relevance to Satellite Image Classification

Understanding multichannel feature extraction is essential for developing convolutional neural networks capable of processing EuroSAT satellite imagery.

RGB satellite images contain information distributed across red, green, and blue channels.

Convolutional filters can learn different weights for each channel, allowing the network to combine color relationships and spatial patterns.

These representations can help distinguish visual characteristics associated with vegetation, water, agricultural fields, roads, and developed areas.

The ability to examine individual channel contributions also provides a foundation for future model interpretation and explainability experiments.

## Next Steps

1. Begin Exercise 7E: Multiple Output Filters and Parameter Counts.
2. Create an `nn.Conv2d` layer with three input channels and multiple output filters.
3. Examine the resulting convolution weight tensor dimensions.
4. Calculate the number of trainable weights and bias parameters.
5. Verify parameter counts using PyTorch.
6. Generate multiple output feature maps from an RGB image.
7. Continue toward Exercise 7F: Manual Multichannel Convolution Verification.

## Session Summary

Completed Exercise 7D of Notebook 02, calculating individual RGB channel convolution responses and combining them into a single feature map.

Strengthened my understanding of how PyTorch performs multichannel convolution and how separate spatial and color-channel contributions produce a unified feature representation.

This session provided practical experience validating convolution operations and visualizing channel-specific feature extraction.

**Current milestone:** Notebook 02 — Exercises 7A through 7D completed.

**Next milestone:** Exercise 7E — Multiple Output Filters and Parameter Counts.

# Learning Log — December 12, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 7E of Notebook 02, focusing on understanding multiple output filters in convolutional neural networks and calculating the number of trainable parameters in PyTorch convolutional layers.

This session built upon Exercises 7A–7D, which introduced multichannel convolution, RGB image processing, and the combination of channel-specific convolution responses.

The primary objective was to understand how increasing the number of output filters affects feature map dimensions, convolutional weight tensors, and model complexity.

### 1. Creating a Convolutional Layer with Multiple Output Filters

Configured a PyTorch convolutional layer capable of processing three-channel RGB images and generating four output feature maps.

- Created an `nn.Conv2d` layer with three input channels.
- Configured four output filters using `out_channels=4`.
- Selected a 3 × 3 kernel with stride 1 and padding 1.
- Enabled bias parameters.
- Examined the resulting convolutional weight and bias tensor dimensions.
- Reinforced the distinction between input channels and output filters.

The convolutional layer was configured as:

```python
multi_filter_layer = nn.Conv2d(
    in_channels=3,
    out_channels=4,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=True
)
```

The resulting weight tensor had shape:

\[
(4,3,3,3)
\]

The bias tensor had shape:

\[
(4)
\]

This demonstrated that each of the four output filters contains three separate 3 × 3 kernels, one for each RGB input channel.

### 2. Calculating Trainable Parameters

Investigated how the architecture of a convolutional layer determines its trainable parameter count.

For an ordinary convolutional layer with one bias per output channel:

\[
N_{\text{total}}=C_{\text{out}}(C_{\text{in}}K_HK_W+1)
\]

Where:

- \(C_{\text{out}}\): Number of output filters.
- \(C_{\text{in}}\): Number of input channels.
- \(K_H\): Kernel height.
- \(K_W\): Kernel width.
- The additional 1 represents the bias parameter associated with each output filter.

For the layer created during this exercise:

\[
N_{\text{weights}}=4\times3\times3\times3=108
\]

\[
N_{\text{biases}}=4
\]

Therefore:

\[
\boxed{N_{\text{total}}=112}
\]

This exercise demonstrated how the number of input channels, output filters, and kernel dimensions determines the number of trainable parameters.

### 3. Verifying Parameter Counts with PyTorch

Used PyTorch to independently verify the parameter count calculated manually.

- Accessed the convolutional layer's parameters using `.parameters()`.
- Used `.numel()` to count the elements in each parameter tensor.
- Applied Python's `sum()` function to calculate the total number of trainable parameters.
- Compared the result with the manually calculated value.
- Reinforced the importance of validating mathematical calculations using code.

The expected parameter count was 112, consisting of 108 weights and four biases.

### 4. Generating Multiple Feature Maps

Applied the convolutional layer to the synthetic RGB image developed in previous exercises.

- Used `torch.no_grad()` to perform a forward pass without tracking gradients.
- Processed an input tensor with shape `(1, 3, 64, 64)`.
- Examined the resulting output tensor dimensions.
- Generated four output feature maps using a single convolutional layer.
- Reinforced the relationship between `out_channels` and the number of output feature maps.

The resulting tensor had shape:

\[
\boxed{(1,4,64,64)}
\]

Because the convolutional layer had randomly initialized weights and had not been trained, the resulting feature maps were not expected to detect specific meaningful patterns consistently.

## Skills Practiced

- Configuring PyTorch `nn.Conv2d` layers
- Understanding multiple output filters
- Interpreting convolutional weight tensor dimensions
- Inspecting bias tensors
- Calculating convolutional parameter counts
- Using `.parameters()` and `.numel()`
- Verifying mathematical calculations with PyTorch
- Understanding the relationship between model architecture and complexity
- Performing forward passes through convolutional layers
- Interpreting output feature map dimensions

## Key Takeaways

A convolutional layer can process multiple input channels and generate multiple output feature maps simultaneously.

For ordinary convolutional layers, the weight tensor has dimensions:

\[
(C_{\text{out}},C_{\text{in}},K_H,K_W)
\]

Each output filter contains a separate kernel for every input channel.

The number of output filters determines the number of output feature maps produced by the layer.

The trainable parameter count depends on the number of input channels, output filters, kernel dimensions, and whether bias parameters are enabled.

Unlike a fully connected layer operating on flattened image data, the number of convolutional weight parameters does not directly depend on the image's height or width.

Understanding parameter counts is important for evaluating model complexity, computational requirements, and architectural design choices.

## Connection to Previous Work

Exercises 7A–7D established how convolutional filters process RGB images and combine information across input channels.

Today's exercise extended that knowledge by introducing multiple output filters and examining how convolutional architecture affects the number of trainable parameters.

This also reinforced concepts developed during Project 01, where I investigated neural-network architectures, parameter counts, and model complexity using PyTorch.

The ability to calculate and interpret parameter counts will be useful when comparing different CNN architectures later in Project 02.

## Relevance to Satellite Image Classification

Understanding convolutional parameter counts will be important when designing the first CNN baseline for the EuroSAT dataset.

Satellite imagery contains complex visual structures that may require multiple filters to represent effectively.

Increasing the number of output filters allows a convolutional layer to learn a greater variety of feature representations, but also increases its parameter count and computational requirements.

These tradeoffs will become important when comparing CNN architectures, evaluating GPU performance, and determining whether more complex models provide meaningful improvements in classification performance.

## Next Steps

1. Begin Exercise 7F: Manual Multichannel Convolution Verification.
2. Create a small three-channel numerical image using NumPy.
3. Define a corresponding multichannel convolution kernel.
4. Calculate the convolution result manually using elementwise multiplication and summation.
5. Verify the result using PyTorch's `F.conv2d()`.
6. Complete Exercise 7G by investigating how removing one input channel's contribution affects the output feature map.
7. Prepare for Exercise 8: GPU-Accelerated Convolution.

## Session Summary

Completed Exercise 7E of Notebook 02, investigating how convolutional layers use multiple output filters and how architectural parameters determine the number of trainable weights and biases.

Developed practical experience calculating parameter counts, verifying those calculations with PyTorch, and interpreting the output dimensions of multichannel convolutional layers.

This session strengthened my understanding of convolutional network architecture and model complexity.

**Current milestone:** Notebook 02 — Exercises 7A through 7E completed.

**Next milestone:** Exercise 7F — Manual Multichannel Convolution Verification.

# Learning Log — December 14, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 7F of Notebook 02, focusing on manually calculating a multichannel convolution using NumPy and verifying the result against PyTorch's implementation.

This session built upon previous exercises involving RGB image processing, channel-specific convolution kernels, multiple output filters, and convolutional parameter counts.

The primary objective was to strengthen my understanding of the mathematics underlying multichannel convolution and demonstrate that PyTorch's optimized implementation produces results consistent with manual calculations.

### 1. Creating a Small Multichannel Image

Constructed a small numerical image containing three input channels to make the convolution calculations easier to inspect.

- Created a three-dimensional NumPy array using `np.array()`.
- Organized the data using the channel-first `(C, H, W)` convention.
- Defined three separate 2 × 2 input channels.
- Used `float32` to represent the numerical values.
- Examined the relationship between image channels and their spatial dimensions.

The input image had shape:

\[
(3,2,2)
\]

This provided a controlled example for investigating how convolution combines information from multiple channels.

### 2. Defining a Multichannel Convolution Kernel

Created a convolution kernel containing separate weights for each input channel.

- Defined a three-dimensional NumPy array containing three 2 × 2 kernels.
- Examined how the kernel dimensions correspond to the input image channels.
- Reviewed the role of positive, negative, and zero weights.
- Reinforced how each input channel contributes to a single convolution output.

The kernel had shape:

\[
(3,2,2)
\]

This demonstrated that one multichannel output filter contains a separate two-dimensional kernel for each input channel.

### 3. Calculating the Convolution Manually

Used NumPy to calculate the convolution output through elementwise multiplication and summation.

- Applied elementwise multiplication between the input image and kernel arrays.
- Used `np.sum()` to combine the products across all three channels.
- Examined the numerical contribution of each input channel.
- Verified the final calculated output.

The channel contributions were:

\[
R=-3
\]

\[
G=-1
\]

\[
B=42
\]

The combined output was:

\[
Y=-3-1+42=\boxed{38}
\]

This calculation demonstrated how channel-specific responses are combined into a single output value during multichannel convolution.

### 4. Verifying the Result with PyTorch

Compared the manually calculated result against PyTorch's functional convolution implementation.

- Converted the NumPy input image and kernel into PyTorch tensors.
- Used `unsqueeze(0)` to add the necessary batch and output-filter dimensions.
- Applied `torch.nn.functional.conv2d()` to perform the convolution.
- Extracted the resulting scalar using `.item()`.
- Used `np.isclose()` to compare the manual and PyTorch results.

Both implementations produced the expected value of 38.

This confirmed that the manual NumPy calculation was consistent with PyTorch's multichannel cross-correlation operation.

## Skills Practiced

- Creating multichannel NumPy arrays
- Understanding channel-first image representations
- Defining multichannel convolution kernels
- Elementwise array multiplication
- Summation across multiple dimensions
- Manual convolution calculations
- Converting NumPy arrays into PyTorch tensors
- Manipulating tensor dimensions using `unsqueeze()`
- Using `torch.nn.functional.conv2d()`
- Extracting scalar tensor values
- Numerical verification using `np.isclose()`

## Key Takeaways

Multichannel convolution combines information from multiple input channels through channel-specific kernel operations.

Each input channel is multiplied by its corresponding kernel, and the resulting products are summed to produce an output value.

For ordinary convolutional layers, each output filter contains a separate kernel for every input channel.

PyTorch's convolution implementation performs the same underlying mathematical operation demonstrated through manual NumPy calculations.

Comparing independent implementations provides a useful technique for verifying numerical algorithms and understanding the behavior of machine-learning frameworks.

Although the operation is commonly called convolution in deep learning, PyTorch implements cross-correlation, meaning the kernels are not flipped before multiplication.

## Connection to Previous Work

Exercise 7D demonstrated how convolution responses from separate RGB channels combine into a single feature map.

Exercise 7E introduced multiple output filters and calculations of convolutional parameter counts.

Today's exercise extended this understanding by verifying multichannel convolution mathematically using a small numerical example.

This also reinforced skills developed throughout Project 01 and Notebook 01, particularly tensor manipulation, numerical computation, array operations, and validating mathematical results through programming.

## Relevance to Satellite Image Classification

Understanding multichannel convolution is essential for developing CNN architectures capable of processing EuroSAT RGB satellite imagery.

Satellite images contain color and spatial information distributed across multiple channels.

Convolutional layers combine this information using learned kernel weights, allowing the network to identify visual characteristics relevant to land-use classification.

Manually verifying multichannel convolution provides a stronger understanding of the operations that will occur within the CNN baseline developed later in Project 02.

This knowledge will also be useful when troubleshooting tensor dimensions, investigating model architectures, and interpreting learned convolutional filters.

## Next Steps

1. Begin Exercise 7G: Final Multichannel Convolution Experiment.
2. Modify an existing convolutional layer to disable one input channel's contribution.
3. Compare the original and modified convolution outputs.
4. Visualize the difference between the resulting feature maps.
5. Verify that the difference corresponds to the removed channel's contribution.
6. Complete Exercise 7 and document the results.
7. Begin Exercise 8: GPU-Accelerated Convolution and Benchmarking on the NVIDIA DGX Spark.

## Session Summary

Completed Exercise 7F of Notebook 02, manually calculating a multichannel convolution using NumPy and verifying the result with PyTorch.

Strengthened my understanding of how channel-specific convolution responses combine mathematically and gained additional experience validating numerical operations across different implementations.

**Current milestone:** Notebook 02 — Exercises 7A through 7F completed.

**Next milestone:** Exercise 7G — Investigating Individual Input Channel Contributions.

# Learning Log — December 14, 2026 (Additional Session)

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** Exercise 7 Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 7G of Notebook 02 and reviewed the concepts covered throughout Exercise 7, marking the completion of the multichannel convolution section.

This session focused on understanding how individual input channels contribute to convolutional feature maps and how modifying a channel's filter weights changes the output.

The review reinforced concepts involving RGB image processing, convolutional weight tensors, multiple output filters, parameter counts, and mathematical verification.

### 1. Exercise 7G — Modifying Input Channel Contributions

Investigated how changing the weights associated with an individual input channel affects a convolutional layer's output.

- Created an independent copy of the previously configured convolutional layer using `copy.deepcopy()`.
- Preserved the original layer's weights for comparison.
- Used `torch.no_grad()` to modify the copied layer's parameters.
- Set the blue-channel kernel weights to zero.
- Applied both the original and modified convolutional layers to the same synthetic RGB image.
- Generated feature maps for comparison.

This demonstrated how individual input channels contribute to the output of a multichannel convolutional layer.

By setting the blue-channel kernel weights to zero, the modified layer no longer incorporated information from that channel.

### 2. Comparing Original and Modified Feature Maps

Used Matplotlib to compare the convolutional outputs before and after disabling the blue-channel contribution.

- Visualized the original combined feature map.
- Visualized the modified feature map without the blue-channel contribution.
- Calculated the difference between the two outputs.
- Displayed the difference as a separate feature map.
- Examined how removing one channel's contribution changed the spatial information represented in the output.

The experiment demonstrated how a convolutional filter combines information from multiple channels and how each channel can influence the resulting feature representation.

### 3. Verifying Channel Contributions Mathematically

Compared the difference between the original and modified convolution outputs with the blue-channel response calculated in Exercise 7D.

- Used `torch.allclose()` to verify numerical agreement.
- Reinforced the relationship between multichannel convolution and the summation of channel-specific responses.
- Confirmed the mathematical reasoning behind disabling one input channel.

For a convolutional layer without bias:

\[
Y=R+G+B
\]

After removing the blue-channel contribution:

\[
Y_{\text{modified}}=R+G
\]

Therefore:

\[
Y-Y_{\text{modified}}=B
\]

This demonstrated that the difference between the two convolution outputs isolates the contribution from the disabled channel.

### 4. Exercise 7 — Conceptual Review

Reviewed the major concepts introduced throughout the multichannel convolution section.

Topics included:

- RGB image representation and channel-first tensor formatting.
- Multichannel convolution mathematics.
- Channel-specific convolution kernels.
- Combining input-channel responses into a single feature map.
- Multiple output filters within a convolutional layer.
- PyTorch convolutional weight tensor dimensions.
- Calculating trainable weights and biases.
- Manual verification of convolution results using NumPy.
- Comparing independent implementations using PyTorch.
- Understanding how channel weights influence feature extraction.

Revisited the standard convolutional weight tensor structure:

\[
(C_{out},C_{in},K_H,K_W)
\]

Also reviewed the trainable parameter count for an ordinary convolutional layer with bias:

\[
N_{\text{parameters}}=C_{out}(C_{in}K_HK_W+1)
\]

These concepts provide the foundation for understanding how convolutional neural networks process RGB images and how their architectural configurations influence model complexity.

## Skills Practiced

- Modifying convolutional layer parameters
- Creating independent copies of PyTorch modules
- Using `copy.deepcopy()`
- Using `torch.no_grad()` for weight modifications
- Analyzing individual input-channel contributions
- Comparing convolutional feature maps
- Performing elementwise tensor subtraction
- Visualizing differences between feature maps
- Verifying numerical results with `torch.allclose()`
- Understanding multichannel convolution mathematics
- Reviewing convolutional parameter calculations
- Interpreting convolutional layer architectures

## Key Takeaways

Multichannel convolution combines information from separate input channels using channel-specific kernel weights.

Each output filter contains a kernel for every input channel in an ordinary convolutional layer.

The individual channel responses are summed to produce an output feature map, with an optional bias added.

Removing one channel's kernel contribution changes the output by the amount that channel originally contributed.

Comparing original and modified convolutional layers provides a useful method for investigating how different inputs influence feature representations.

The number of output filters determines how many feature maps are produced, while the number of input channels determines how many channel-specific kernels each output filter contains.

Convolutional parameter counts depend on the numbers of input and output channels, kernel dimensions, and bias configuration.

These concepts are essential for understanding and designing convolutional neural networks that process color images.

## Exercise 7 — Overall Accomplishments

Completed all seven sections of Exercise 7:

1. **7A:** Understanding multichannel convolution.
2. **7B:** Creating synthetic RGB images.
3. **7C:** Applying multichannel convolution using PyTorch.
4. **7D:** Visualizing individual channel contributions.
5. **7E:** Multiple output filters and parameter counts.
6. **7F:** Manual multichannel convolution verification.
7. **7G:** Investigating individual input-channel contributions.

The completed exercises established both a mathematical and practical understanding of how convolutional layers process images containing multiple input channels.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, tensor manipulation, normalization, and GPU operations.

Earlier sections of Notebook 02 introduced convolution mathematics, reusable NumPy implementations, stride, padding, edge detection, feature maps, and ReLU activation.

Exercise 7 combined these concepts into a more complete understanding of multichannel convolution.

The exercises also reinforced concepts from Project 01, including PyTorch module construction, parameter management, tensor operations, and model architecture analysis.

## Relevance to Satellite Image Classification

Understanding multichannel convolution is essential for developing CNN architectures capable of processing EuroSAT RGB satellite images.

Satellite imagery contains spatial and color information that can help distinguish different land-use categories.

Convolutional filters can learn to combine these sources of information to identify characteristics associated with vegetation, water, roads, agricultural fields, and developed environments.

The ability to analyze individual channel contributions also provides a foundation for future model interpretation and explainability experiments.

## Next Steps

1. Begin Exercise 8: GPU-Accelerated Convolution and Benchmarking.
2. Review how PyTorch transfers image tensors and convolutional layers between CPU and GPU.
3. Perform convolution operations using CUDA on the NVIDIA DGX Spark.
4. Measure convolution execution time.
5. Compare CPU and GPU performance using equivalent workloads.
6. Investigate the effects of batch size and image dimensions on performance.
7. Complete Notebook 02 and prepare for Notebook 03: Satellite Dataset Exploration.

## Session Summary

Completed Exercise 7G and reviewed the concepts covered throughout Exercise 7 of Notebook 02.

Developed practical experience isolating individual input-channel contributions, modifying convolutional weights, comparing feature maps, and verifying the mathematical behavior of multichannel convolution.

Successfully completed the multichannel convolution section, establishing the foundation needed to begin GPU-accelerated convolution experiments.

**Current milestone:** Notebook 02 — Exercises 1–7 completed.

**Next milestone:** Exercise 8 — GPU-Accelerated Convolution and Benchmarking.

# Learning Log — December 15, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Status:** In Progress — Exercise 8A Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Began Exercise 8 of Notebook 02, focusing on GPU-accelerated convolution and performance benchmarking using PyTorch on the NVIDIA DGX Spark.

Completed the introductory Markdown documentation and Exercise 8A, which covered GPU configuration, CUDA availability, device management, and the computational advantages of GPU-based convolution.

This session marked the transition from understanding how convolutional operations work mathematically to investigating how efficiently they execute on different computing devices.

### 1. Creating the Exercise 8 Documentation

Added a new Markdown section introducing GPU convolution and performance benchmarking.

- Established the objectives and scope of Exercise 8.
- Documented the research questions guiding the upcoming experiments.
- Outlined the methodology for comparing CPU and GPU convolution performance.
- Identified important benchmarking considerations, including warm-up iterations, repeated measurements, and synchronization.
- Established latency, throughput, and relative speedup as the primary performance metrics.

The documentation provides a structured foundation for the remaining experiments in Exercise 8.

### 2. Exercise 8A — Understanding GPU Convolution

Reviewed why GPUs are particularly well suited to convolutional neural network workloads.

- Examined how convolution operations involve large numbers of independent mathematical calculations.
- Reviewed the parallel processing capabilities of GPUs.
- Investigated how increasing batch size, image dimensions, and filter counts affects computational requirements.
- Compared the general characteristics of CPU and GPU execution.
- Discussed why GPU acceleration does not guarantee faster execution for every workload.

An important observation was that small operations may execute efficiently on CPUs because GPU kernel-launch overhead and related costs can outweigh the advantages of parallelism.

Larger convolutional workloads can provide more opportunities for GPU acceleration.

### 3. Understanding Convolutional Workload Dimensions

Examined a representative convolutional layer configured with:

- Three input channels.
- Thirty-two output filters.
- A 3 × 3 convolution kernel.
- Stride 1 and padding 1.

For a batch of 64 RGB images measuring 128 × 128 pixels, the input tensor has shape:

\[
(64,3,128,128)
\]

The output tensor has shape:

\[
(64,32,128,128)
\]

The total number of output elements is:

\[
64\times32\times128\times128
=\boxed{33,554,432}
\]

This calculation illustrated how convolutional workloads can grow substantially when processing larger batches or generating additional feature maps.

### 4. Inspecting the DGX Spark Environment

Used PyTorch and Python to inspect the computational environment.

- Imported PyTorch, NumPy, pandas, Matplotlib, and supporting Python libraries.
- Used `torch.__version__` to inspect the installed PyTorch version.
- Used `torch.version.cuda` to inspect CUDA compatibility information.
- Checked GPU availability using `torch.cuda.is_available()`.
- Examined the available CUDA device information.
- Used `platform.machine()` to inspect the CPU architecture.
- Used `torch.get_num_threads()` to inspect PyTorch's configured CPU thread count.

These checks established the environment information needed to document and reproduce future CPU-versus-GPU performance measurements.

### 5. Configuring CPU and GPU Devices

Defined PyTorch device objects for CPU and CUDA execution.

```python
cpu_device = torch.device("cpu")

gpu_device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

Reviewed how PyTorch uses device objects to determine where tensors and neural-network modules are stored and where their operations execute.

Added a CUDA availability assertion to ensure that the later GPU benchmarking experiments are conducted in a CUDA-enabled environment.

This reinforced the importance of explicitly managing device placement when working with GPU-accelerated machine-learning workloads.

## Skills Practiced

- Documenting experimental objectives in Jupyter notebooks
- Understanding GPU parallel processing
- Analyzing convolutional computational workloads
- Interpreting convolution input and output dimensions
- Inspecting the PyTorch and CUDA environment
- Checking CUDA device availability
- Examining CPU architecture and thread configuration
- Creating PyTorch device objects
- Understanding CPU and GPU device placement
- Preparing reproducible benchmarking experiments

## Key Takeaways

Convolutional neural networks perform mathematical operations that can benefit substantially from GPU parallelism.

The computational demands of convolution increase with batch size, image resolution, kernel dimensions, input channels, and output filters.

GPU acceleration is workload-dependent. Small operations may not benefit significantly from GPU execution because of associated overhead.

PyTorch provides built-in functionality for inspecting CUDA availability and managing execution devices.

Reliable performance benchmarking requires understanding the hardware and software environment before conducting experiments.

Recording system configuration is important for reproducibility and meaningful performance comparisons.

## Connection to Previous Work

Exercises 1–7 of Notebook 02 established the mathematical and practical foundations of convolutional neural networks.

Those exercises covered manual convolution calculations, edge detection, stride, padding, PyTorch convolutional layers, feature maps, activation functions, and multichannel RGB convolution.

Exercise 8 builds upon this foundation by investigating the computational performance of convolution operations.

This work also connects directly to Project 00, where I benchmarked CPU and GPU processing using the NYC Yellow Taxi dataset.

The benchmarking principles developed during that project, including repeated measurements and performance comparisons, will now be applied to deep-learning operations.

Additionally, Project 01 introduced GPU-based neural-network training using PyTorch, providing experience with CUDA tensors and model execution.

Exercise 8 combines these earlier experiences within a computer-vision context.

## Relevance to Satellite Image Classification

GPU acceleration will play an important role in training convolutional neural networks on the EuroSAT dataset.

The classification models developed later in Project 02 will repeatedly process batches of satellite images through multiple convolutional layers.

Understanding how GPU performance changes with batch size and workload complexity will help guide future decisions involving:

- CNN architecture design.
- Training batch size selection.
- Computational efficiency.
- GPU memory usage.
- Training throughput.
- Performance optimization.

These concepts will also support comparisons between custom CNN architectures and more advanced pretrained models.

## Next Steps

1. Begin Exercise 8B: Running Convolution on CPU and GPU.
2. Generate a synthetic batch of RGB images using PyTorch.
3. Create an `nn.Conv2d` layer for the benchmarking experiments.
4. Construct an identical GPU copy of the convolutional layer.
5. Transfer the input tensor to the CUDA device.
6. Execute equivalent convolution operations on both devices.
7. Compare the resulting output tensor shapes and numerical values.
8. Continue to Exercise 8C to investigate CUDA synchronization and accurate GPU timing.

## Session Summary

Began Exercise 8 of Notebook 02 by creating the introductory documentation and completing Exercise 8A.

Reviewed the computational characteristics of convolution, explored the advantages and limitations of GPU acceleration, inspected the DGX Spark's PyTorch environment, and configured CPU and GPU device objects.

Established the foundation for conducting reproducible convolutional performance benchmarks.

**Current milestone:** Notebook 02 — Exercises 1–7 and 8A completed.

**Next milestone:** Exercise 8B — Running Equivalent Convolution Operations on CPU and GPU.

# Learning Log — December 16, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 8B Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 8B of Notebook 02, focusing on executing equivalent convolutional operations on CPU and GPU using PyTorch.

This session built upon Exercise 8A, which introduced GPU acceleration, CUDA configuration, and device management.

The primary objective was to establish that identical convolutional operations could execute on both devices and produce numerically comparable results before beginning performance benchmarking.

### 1. Creating a Synthetic Image Batch

Generated a batch of synthetic RGB images for convolutional processing.

- Used `torch.manual_seed(42)` to support reproducibility.
- Created a batch containing 16 synthetic images.
- Configured each image with three color channels and spatial dimensions of 128 × 128 pixels.
- Used `torch.rand()` to generate random floating-point pixel values.
- Selected the `float32` data type.
- Inspected the resulting tensor dimensions and device placement.

The input tensor had shape:

\[
\boxed{(16,3,128,128)}
\]

This provided a consistent input dataset for comparing CPU and GPU convolution operations.

### 2. Configuring the CPU Convolutional Layer

Created a PyTorch convolutional layer to process the synthetic RGB images.

The layer was configured as follows:

```python
conv_cpu = nn.Conv2d(
    in_channels=3,
    out_channels=32,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=True
)

conv_cpu.eval()
```

The configuration included:

- Three input channels corresponding to RGB image data.
- Thirty-two output filters.
- A 3 × 3 convolution kernel.
- Stride 1 and padding 1 to preserve spatial dimensions.
- Bias parameters enabled.

Used `.eval()` to place the module in evaluation mode.

This configuration produced 32 output feature maps for every input image.

### 3. Creating an Identical GPU Convolutional Layer

Created a GPU version of the convolutional layer while preserving the original weights.

- Used `copy.deepcopy()` to duplicate the CPU convolutional module.
- Transferred the copied module to the CUDA device using `.to()`.
- Transferred the synthetic input tensor to the GPU.
- Examined how PyTorch manages tensor and model device placement.
- Maintained identical convolutional parameters across both devices.

This established an important requirement for a fair benchmarking experiment: both devices must perform equivalent calculations using the same model parameters and input data.

### 4. Performing CPU and GPU Forward Passes

Executed the convolutional operation on both devices.

- Used `torch.inference_mode()` to disable autograd-related work during inference.
- Applied the CPU convolutional layer to the CPU input tensor.
- Applied the GPU convolutional layer to the GPU input tensor.
- Used `torch.cuda.synchronize()` to ensure queued CUDA operations completed.
- Inspected the output tensor dimensions from both implementations.

Both outputs had the expected shape:

\[
\boxed{(16,32,128,128)}
\]

This confirmed that the convolutional layers produced the same output dimensions despite executing on different hardware.

### 5. Comparing Numerical Results

Investigated whether the CPU and GPU implementations produced numerically equivalent convolutional outputs.

- Transferred the GPU output tensor back to the CPU.
- Calculated the maximum absolute difference between the outputs.
- Used `torch.allclose()` to test numerical agreement within specified tolerances.
- Reviewed why floating-point results may differ slightly between CPU and GPU implementations.

The comparison used:

```python
torch.allclose(
    output_cpu,
    output_gpu_cpu,
    rtol=1e-3,
    atol=1e-5
)
```

This exercise reinforced the distinction between exact numerical equality and approximate floating-point equivalence.

CPU and GPU implementations may use different optimized algorithms and floating-point operation orders, potentially producing small numerical differences even when they perform mathematically equivalent calculations.

Establishing numerical agreement provides a foundation for meaningful performance comparisons.

## Skills Practiced

- Creating reproducible synthetic image batches
- Generating random PyTorch tensors
- Configuring convolutional layers with `nn.Conv2d`
- Managing CPU and GPU device placement
- Copying model parameters using `copy.deepcopy()`
- Transferring tensors and modules using `.to()`
- Using `.eval()` and `torch.inference_mode()`
- Executing GPU convolution with CUDA
- Synchronizing GPU execution
- Inspecting convolutional output tensor dimensions
- Comparing numerical outputs across devices
- Using `torch.allclose()` for floating-point validation
- Calculating maximum absolute numerical differences

## Key Takeaways

PyTorch provides a consistent programming interface for executing convolutional operations on both CPU and GPU hardware.

Convolutional modules and input tensors must be located on compatible devices before executing a forward pass.

Using identical input tensors and model parameters is essential for making meaningful comparisons between implementations.

The number of output channels determines how many feature maps a convolutional layer produces.

`torch.inference_mode()` reduces autograd-related overhead when gradient computation is unnecessary.

CUDA operations can execute asynchronously relative to the CPU, making synchronization important when coordinating GPU computations and measuring execution time.

Numerical outputs from different devices may contain small floating-point differences even when the calculations are mathematically equivalent.

Validating computational correctness should precede performance benchmarking.

## Connection to Previous Work

Exercise 8A introduced GPU convolution, system configuration, CUDA availability, and device management.

Today's exercise extended that foundation by executing equivalent convolutional operations on the CPU and GPU.

This also reinforced concepts developed earlier in Notebook 02, including convolutional layer configuration, input and output tensor dimensions, multiple output filters, and forward passes.

Project 01 introduced GPU-based neural-network training with PyTorch, while Project 00 involved benchmarking CPU and GPU data-processing performance.

Exercise 8B combines these experiences by applying reproducibility and numerical validation techniques to convolutional neural networks.

## Relevance to Satellite Image Classification

The ability to execute CNN operations on GPU hardware will be essential when developing and training models for the EuroSAT satellite image classification project.

Training CNNs involves repeatedly processing image batches through convolutional layers, often with many filters and multiple stages of feature extraction.

GPU acceleration can reduce the computational time required for these operations, depending on workload characteristics.

Verifying that CPU and GPU implementations produce comparable numerical outputs also provides confidence in the correctness of model execution across devices.

This foundation will support future experiments involving CNN training, batch-size optimization, model architecture comparisons, and computational performance analysis.

## Next Steps

1. Begin Exercise 8C: Understanding CUDA Timing and Synchronization.
2. Investigate why asynchronous CUDA execution can produce misleading timing measurements.
3. Compare ordinary Python timing with appropriately synchronized GPU timing.
4. Review the role of warm-up iterations before collecting performance measurements.
5. Prepare to implement reusable CPU and GPU benchmark functions.
6. Continue toward Exercise 8E, investigating how batch size affects latency, throughput, and GPU acceleration.

## Session Summary

Completed Exercise 8B of Notebook 02, executing equivalent convolutional operations on CPU and GPU using PyTorch.

Created reproducible synthetic RGB image batches, configured identical convolutional layers across devices, performed forward passes, and examined numerical agreement between the outputs.

Strengthened my understanding of CUDA device management, inference execution, GPU synchronization, and computational validation.

This session established the correctness-validation foundation for the performance benchmarking experiments that follow.

**Current milestone:** Notebook 02 — Exercises 1–7 and 8A–8B completed.

**Next milestone:** Exercise 8C — Understanding CUDA Timing, Synchronization, and Warm-Up.

# Learning Log — December 17, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 8C Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 8C of Notebook 02, focusing on CUDA execution timing, GPU synchronization, and warm-up procedures for reliable performance benchmarking.

This session built upon Exercise 8B, where I executed equivalent convolutional operations on the CPU and GPU using PyTorch.

The primary objective was to understand why GPU performance measurements require different considerations from CPU measurements and how to avoid misleading benchmark results.

### 1. Understanding Asynchronous CUDA Execution

Investigated how CUDA operations execute asynchronously relative to the CPU.

- Reviewed how Python submits computational operations to the GPU.
- Examined the distinction between launching a CUDA operation and completing its execution.
- Investigated why ordinary Python timing methods can underestimate GPU execution time.
- Explored how asynchronous execution can affect the accuracy of performance comparisons.
- Reinforced the importance of understanding hardware execution behavior when benchmarking accelerated workloads.

A key concept was that Python may return control to the application before the GPU completes its queued operations.

Consequently, measuring only the time required to submit an operation does not necessarily represent its actual execution time.

### 2. Understanding CUDA Synchronization

Studied the role of CUDA synchronization in performance measurement.

- Reviewed the purpose of `torch.cuda.synchronize()`.
- Examined how synchronization ensures that previously queued CUDA operations have completed.
- Investigated how synchronization can be incorporated into a timing procedure.
- Compared unsynchronized Python timing with a synchronization-aware approach.
- Reviewed the distinction between CPU-side wall-clock timing and GPU execution timing.

The synchronization-aware approach follows this structure:

```python
torch.cuda.synchronize()

start = time.perf_counter()

with torch.inference_mode():
    output = conv_gpu(images_gpu)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start
```

This approach measures elapsed wall-clock time while ensuring that the GPU operation has completed before the ending timestamp is recorded.

The measured time includes CPU-side dispatch and synchronization overhead, making it distinct from timing only the execution of GPU operations.

### 3. Understanding GPU Warm-Up Procedures

Investigated why warm-up iterations are important before collecting benchmark measurements.

- Reviewed initialization overhead associated with initial GPU operations.
- Examined how the first convolution may trigger additional setup or optimized algorithm selection.
- Discussed why measuring only the first execution can produce unrepresentative results.
- Explored the use of repeated warm-up iterations before timing.
- Reviewed how warming up the CPU and GPU helps establish more representative execution conditions.

Used the following general warm-up structure:

```python
warmup_iterations = 10

with torch.inference_mode():

    for _ in range(warmup_iterations):
        _ = conv_cpu(images_cpu)

    for _ in range(warmup_iterations):
        _ = conv_gpu(images_gpu)

torch.cuda.synchronize()
```

The warm-up process prepares both implementations for subsequent performance measurements.

### 4. Connecting Timing Methodology to Reliable Benchmarking

Reviewed the importance of designing performance experiments that measure comparable operations under controlled conditions.

Important considerations included:

- Using identical convolutional architectures and input data.
- Excluding initialization overhead from steady-state execution measurements.
- Synchronizing GPU operations when using CPU-side timers.
- Repeating measurements to account for execution-time variation.
- Distinguishing computation time from memory-transfer overhead.
- Clearly documenting the timing method used.

This reinforced that reliable benchmarking requires more than simply recording execution times.

The methodology must account for how the underlying hardware and software execute the operations being measured.

## Skills Practiced

- Understanding asynchronous CUDA execution
- Using `torch.cuda.synchronize()`
- Measuring elapsed time with `time.perf_counter()`
- Understanding CPU-side versus GPU execution timing
- Designing GPU synchronization procedures
- Implementing benchmark warm-up iterations
- Understanding first-run initialization overhead
- Using `torch.inference_mode()`
- Preparing reproducible performance experiments
- Evaluating potential sources of benchmarking error

## Key Takeaways

CUDA operations are generally asynchronous relative to CPU execution, meaning that Python can continue before queued GPU operations have finished.

Ordinary CPU-side timing without synchronization may measure the submission of GPU operations rather than their full execution.

`torch.cuda.synchronize()` provides a way to ensure queued CUDA operations have completed before measuring the end of an operation.

Warm-up iterations help reduce the influence of initial setup costs on steady-state benchmark measurements.

Accurate GPU benchmarking requires careful timing methodology, repeated measurements, and an understanding of hardware execution behavior.

CPU wall-clock measurements and GPU execution-time measurements are not necessarily identical metrics and should be interpreted accordingly.

Performance comparisons are only meaningful when their methodology and limitations are clearly documented.

## Connection to Previous Work

Exercise 8A introduced GPU acceleration, CUDA availability, and device configuration.

Exercise 8B established that equivalent convolutional operations could execute on CPU and GPU hardware using identical inputs and model parameters.

Today's exercise extended that foundation by introducing the timing considerations necessary to compare their performance meaningfully.

This also connected directly to Project 00, where I conducted CPU-versus-GPU data-processing benchmarks using the NYC Yellow Taxi dataset.

The same principles of reproducibility, repeated measurement, and controlled experimentation apply to benchmarking neural-network operations.

Project 01 also provided experience executing PyTorch models on GPU hardware, making the timing concepts introduced in this exercise relevant to future deep-learning training experiments.

## Relevance to Satellite Image Classification

Understanding CUDA timing and synchronization will be important when evaluating convolutional neural networks trained on the EuroSAT dataset.

Future experiments will involve comparing model architectures, training configurations, inference latency, and computational efficiency.

Reliable timing measurements will help distinguish meaningful performance improvements from differences caused by benchmarking methodology.

These skills will be particularly useful when evaluating custom CNN architectures against more advanced models such as ResNet and EfficientNet.

They also provide a foundation for investigating how batch size and GPU utilization influence the efficiency of satellite image classification workloads.

## Next Steps

1. Begin Exercise 8D: Building Reusable Benchmark Functions.
2. Implement a CPU benchmarking function using `time.perf_counter()`.
3. Implement a GPU benchmarking function using CUDA events.
4. Incorporate warm-up iterations into both functions.
5. Collect repeated execution-time measurements.
6. Calculate median latency to reduce sensitivity to outliers.
7. Compare CPU and GPU timing methodology.
8. Prepare for Exercise 8E, which will investigate the effect of batch size on latency, throughput, and GPU speedup.

## Session Summary

Completed Exercise 8C of Notebook 02, investigating CUDA timing, synchronization, and warm-up procedures for reliable GPU performance benchmarking.

Strengthened my understanding of asynchronous GPU execution and the challenges involved in accurately measuring convolutional operations.

Established the timing methodology needed to begin developing reusable CPU and GPU benchmarking functions in Exercise 8D.

**Current milestone:** Notebook 02 — Exercises 1–7 and 8A–8C completed.

**Next milestone:** Exercise 8D — Building Reusable CPU and GPU Benchmark Functions.

# Learning Log — December 18, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 8D Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 8D of Notebook 02, focusing on developing reusable CPU and GPU benchmarking functions for measuring PyTorch convolutional performance.

This session built upon Exercise 8C, which introduced asynchronous CUDA execution, GPU synchronization, timing methodology, and warm-up procedures.

The primary objective was to convert those concepts into reusable Python functions capable of measuring convolutional inference latency consistently across different workloads.

### 1. Developing a Reusable CPU Benchmark Function

Implemented a Python function for measuring convolutional forward-pass execution time on the CPU.

- Defined a reusable `benchmark_cpu()` function accepting a model, input tensor, and number of measurement repetitions.
- Used `time.perf_counter()` to obtain high-resolution wall-clock timestamps.
- Incorporated warm-up iterations before collecting timing measurements.
- Executed forward passes within `torch.inference_mode()` to avoid unnecessary autograd overhead.
- Recorded individual execution times in a Python list.
- Converted measurements from seconds to milliseconds.
- Calculated median execution latency using NumPy.

The function returns a single representative latency measurement in milliseconds.

This approach provides a reusable method for evaluating CPU inference performance without repeatedly implementing timing logic.

### 2. Developing a Reusable GPU Benchmark Function

Implemented a separate function for measuring convolutional execution latency using CUDA events.

- Defined `benchmark_gpu()` with arguments similar to the CPU benchmarking function.
- Created CUDA timing events using `torch.cuda.Event(enable_timing=True)`.
- Recorded start and end events around each convolutional forward pass.
- Used event synchronization to ensure the GPU completed the measured operation.
- Calculated elapsed time using `start.elapsed_time(end)`.
- Repeated measurements to collect multiple GPU execution times.
- Used the median to summarize the results.

CUDA events allowed the experiment to measure GPU execution-stream timing rather than relying exclusively on CPU-side timestamps.

This reinforced the importance of selecting timing methods appropriate to the hardware being evaluated.

### 3. Incorporating Warm-Up Iterations

Integrated warm-up procedures into both benchmark functions.

- Performed multiple forward passes before recording measurements.
- Reviewed how initial execution overhead can influence benchmark results.
- Used CUDA synchronization after GPU warm-up.
- Separated warm-up operations from measured iterations.
- Reinforced the importance of measuring steady-state performance rather than relying on a single execution.

Warm-up iterations help reduce the influence of initialization costs and other first-run effects, although they do not eliminate all sources of performance variation.

### 4. Using Repeated Measurements and Median Latency

Investigated how repeated measurements can improve the reliability of performance comparisons.

Rather than measuring a convolution operation only once, the benchmark functions collect execution times across multiple repetitions.

The median is calculated as:

\[
\widetilde{t}=\operatorname{median}(t_1,t_2,\ldots,t_n)
\]

Where \(t_i\) represents an individual execution-time measurement.

Using the median reduces the influence of occasional unusually slow measurements.

This provides a more robust summary of typical execution latency than relying on a single timing result.

### 5. Executing the First CPU and GPU Benchmark

Used the completed benchmarking functions to compare convolution execution on the CPU and GPU.

- Applied the CPU benchmark function to the previously configured CPU convolutional layer.
- Applied the GPU benchmark function to the equivalent CUDA convolutional layer.
- Obtained median execution latencies in milliseconds.
- Calculated the ratio between CPU and GPU execution times.
- Reviewed how to interpret relative speedup.

The speedup calculation was:

\[
\boxed{\text{Speedup}=\frac{T_{\text{CPU}}}{T_{\text{GPU}}}}
\]

A value greater than 1 indicates a GPU advantage under the measured timing definitions.

A value below 1 indicates that the measured GPU operation took longer than the CPU operation.

An important consideration is that the CPU benchmark measures wall-clock execution latency, while the GPU benchmark uses CUDA events to measure execution-stream time.

These measurements are useful for an introductory performance comparison but do not represent completely identical end-to-end timing boundaries.

The actual benchmark results will serve as a foundation for the larger batch-size experiments in Exercise 8E.

## Skills Practiced

- Developing reusable Python benchmarking functions
- Measuring CPU execution time with `time.perf_counter()`
- Using CUDA events for GPU timing
- Creating `torch.cuda.Event` objects
- Synchronizing GPU operations
- Incorporating benchmark warm-up procedures
- Performing repeated performance measurements
- Using `torch.inference_mode()`
- Calculating median execution latency with NumPy
- Converting timing measurements into milliseconds
- Calculating relative CPU-to-GPU speedup
- Designing reusable experimental utilities
- Evaluating benchmarking methodology and limitations

## Key Takeaways

CPU and GPU execution timing require different considerations because CUDA operations normally execute asynchronously relative to the CPU.

Python's `time.perf_counter()` provides high-resolution wall-clock timing suitable for measuring synchronous CPU operations.

CUDA events provide a way to measure elapsed execution-stream time for GPU operations.

Warm-up iterations help reduce the influence of initial setup overhead on benchmark measurements.

Repeated measurements provide a more reliable representation of performance than a single execution.

Median latency is useful because it reduces sensitivity to unusually slow measurements.

Reusable benchmarking functions make it easier to evaluate multiple workloads consistently and reduce duplicated code.

CPU wall-clock latency and GPU event-based latency have different measurement boundaries, so speedup calculations must be interpreted carefully.

## Connection to Previous Work

Exercise 8C introduced CUDA synchronization, asynchronous execution, and warm-up methodology.

Today's exercise translated those concepts into reusable benchmarking functions.

This work also connects directly to Project 00, where I benchmarked CPU and GPU processing using the NYC Yellow Taxi dataset.

Both projects emphasize controlled experiments, repeated measurements, performance metrics, and reproducible methodology.

Project 01 introduced PyTorch neural-network training and inference on GPU hardware.

The benchmarking functions developed during this session extend those experiences into computer vision and could be adapted for future model inference experiments.

## Relevance to Satellite Image Classification

Reusable benchmarking utilities will be valuable when evaluating CNN architectures for the EuroSAT dataset.

Future experiments may involve comparing custom CNN models, ResNet architectures, EfficientNet models, and other image classification approaches.

In addition to classification accuracy, computational performance will be an important consideration.

The methods developed during this session can support investigations involving:

- Model inference latency.
- Image processing throughput.
- Batch-size optimization.
- CPU versus GPU execution efficiency.
- Model architecture complexity.
- Computational resource utilization.

Understanding these performance characteristics will help evaluate tradeoffs between classification accuracy and computational cost.

## Next Steps

1. Begin Exercise 8E: Benchmarking Different Batch Sizes.
2. Establish a range of batch sizes for the experiment.
3. Generate equivalent synthetic RGB image batches for CPU and GPU execution.
4. Apply the reusable benchmarking functions to each batch size.
5. Record median CPU and GPU execution latency.
6. Calculate relative speedup for each workload.
7. Calculate image throughput in images per second.
8. Store the results in a pandas DataFrame.
9. Continue to Exercise 8F to visualize performance trends.

## Session Summary

Completed Exercise 8D of Notebook 02, developing reusable CPU and GPU benchmarking functions for measuring convolutional inference performance.

Implemented high-resolution CPU timing, CUDA event-based GPU timing, warm-up procedures, repeated measurements, and median latency calculations.

Strengthened my understanding of experimental design and performance measurement while creating reusable benchmarking utilities for future deep-learning experiments.

**Current milestone:** Notebook 02 — Exercises 1–7 and 8A–8D completed.

**Next milestone:** Exercise 8E — Investigating Batch Size, Convolution Latency, Throughput, and GPU Speedup.

# Learning Log — December 19, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 8E Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 8E of Notebook 02, focusing on evaluating CPU and GPU convolutional performance across different batch sizes using PyTorch.

This session built upon Exercise 8D, where I developed reusable CPU and GPU benchmarking functions incorporating warm-up iterations, repeated measurements, and median execution-time calculations.

The primary objective was to investigate how the size of an image batch influences convolutional latency, throughput, and relative CPU-versus-GPU performance.

### 1. Designing the Batch-Size Benchmark

Established an experiment to compare convolutional performance across multiple workloads.

- Selected batch sizes of 1, 8, 16, 32, and 64 images.
- Used synthetic RGB images with spatial dimensions of 128 × 128 pixels.
- Maintained a consistent convolutional architecture across experiments.
- Used three input channels and thirty-two output filters.
- Configured a 3 × 3 convolution kernel with padding of 1.
- Used `float32` tensors to maintain consistent numerical precision.
- Applied the benchmarking functions developed in Exercise 8D.

The batch sizes were:

\[
N\in\{1,8,16,32,64\}
\]

The experiment was designed to reveal how execution characteristics change as the amount of work increases.

### 2. Preparing Equivalent CPU and GPU Workloads

Created equivalent convolutional operations for both computing devices.

- Initialized a PyTorch `nn.Conv2d` layer on the CPU.
- Created a GPU copy using `copy.deepcopy()`.
- Transferred the copied convolutional layer to CUDA.
- Generated synthetic image batches using `torch.rand()`.
- Transferred each batch to the GPU for accelerated processing.
- Maintained identical input data and convolutional weights for both implementations.

This ensured that differences in performance could be examined without changing the underlying mathematical workload.

### 3. Measuring CPU and GPU Execution Latency

Applied the reusable benchmark functions to each batch size.

- Used `benchmark_cpu()` to measure CPU forward-pass latency.
- Used `benchmark_gpu()` to measure GPU execution latency with CUDA events.
- Incorporated warm-up iterations before collecting measurements.
- Recorded repeated execution times.
- Calculated median execution latency in milliseconds.
- Compared the resulting CPU and GPU measurements.

The experiment produced latency measurements for each tested batch size.

These measurements will support further investigation into how convolutional workloads scale across different computing architectures.

An important methodological consideration is that the CPU benchmark measures host-side wall-clock latency, while the CUDA-event benchmark measures GPU execution-stream elapsed time.

These metrics are useful for studying performance trends but should not be interpreted as identical end-to-end application latency measurements.

### 4. Calculating Relative GPU Speedup

Calculated the ratio between CPU and GPU execution times for each workload.

The speedup formula was:

\[
\boxed{\text{Speedup}=\frac{T_{\text{CPU}}}{T_{\text{GPU}}}}
\]

Where:

- \(T_{\text{CPU}}\) represents measured CPU latency.
- \(T_{\text{GPU}}\) represents measured GPU latency.

A speedup greater than 1 indicates that the measured CPU execution time was longer than the GPU execution time.

A value below 1 indicates the opposite.

This calculation provided a standardized metric for comparing relative performance across different batch sizes.

The actual speedup values remain recorded in the notebook's experimental results rather than being assumed in this learning log.

### 5. Calculating Image Processing Throughput

Calculated the number of images processed per second for both the CPU and GPU.

Throughput was defined as:

\[
\boxed{\text{Throughput}=\frac{\text{Batch Size}}{\text{Execution Time in Seconds}}}
\]

Using latency measured in milliseconds:

\[
\text{Throughput}=\frac{1000N}{T_{\text{ms}}}
\]

Where \(N\) represents the batch size.

This introduced an important distinction between two performance metrics:

**Latency:** The time required to process a batch of images.

**Throughput:** The number of images processed per second.

A larger batch may take more total time to process while achieving higher throughput.

Understanding this distinction will be particularly important when selecting batch sizes for future CNN training and inference experiments.

### 6. Organizing Benchmark Results with pandas

Collected the benchmark measurements and derived metrics in a structured format.

- Created a list to store the results of each experiment.
- Recorded the tested batch size.
- Stored median CPU and GPU latency.
- Calculated and recorded relative speedup.
- Calculated CPU image throughput.
- Calculated GPU image throughput.
- Converted the collected results into a pandas DataFrame.
- Displayed the results for comparison.

The resulting DataFrame contained the following columns:

| Column | Description |
|---|---|
| `batch_size` | Number of images processed |
| `cpu_ms` | Median CPU execution time |
| `gpu_ms` | Median GPU execution time |
| `speedup` | CPU-to-GPU latency ratio |
| `cpu_images_sec` | CPU image throughput |
| `gpu_images_sec` | GPU image throughput |

This created a structured experimental dataset for the visualization and interpretation tasks in Exercise 8F.

## Skills Practiced

- Designing controlled benchmarking experiments
- Investigating workload scaling
- Generating synthetic PyTorch image batches
- Configuring equivalent CPU and GPU models
- Reusing Python benchmarking functions
- Measuring convolutional inference latency
- Calculating median execution times
- Calculating relative GPU speedup
- Computing image-processing throughput
- Understanding latency-versus-throughput tradeoffs
- Collecting experimental results in Python dictionaries
- Building pandas DataFrames
- Organizing performance measurements for visualization
- Evaluating benchmarking limitations

## Key Takeaways

Batch size is an important factor influencing convolutional performance.

Increasing batch size increases the total computational workload but may also allow GPUs to utilize their parallel processing capabilities more effectively.

Latency and throughput measure different aspects of system performance and must be interpreted separately.

A larger batch can produce greater image throughput even when its total execution latency is higher.

Relative speedup provides a convenient way to compare measured CPU and GPU execution times, but its interpretation depends on the timing methodology.

Controlling model architecture, input data, numerical precision, and measurement procedures is essential for meaningful hardware comparisons.

Collecting benchmark results in a pandas DataFrame makes it easier to analyze performance trends and produce reproducible visualizations.

Actual performance characteristics must be established experimentally rather than assumed from hardware specifications.

## Connection to Previous Work

Exercise 8D introduced reusable CPU and GPU benchmarking functions.

Today's exercise applied those functions across multiple workload configurations, transforming individual timing measurements into a structured performance experiment.

This work connects directly to Project 00, where I benchmarked CPU and GPU data-processing operations using the NYC Yellow Taxi dataset.

Both projects involve computational performance measurement, experimental reproducibility, and the interpretation of hardware acceleration.

Project 01 also introduced GPU-based neural-network training with PyTorch.

The performance measurements developed in Exercise 8E extend those experiences into convolutional neural networks and computer vision.

The experiment also reinforces statistical concepts involving repeated measurements, median values, and comparative analysis.

## Relevance to Satellite Image Classification

Batch-size selection will be important when developing and training CNN architectures for the EuroSAT dataset.

Different batch sizes can influence GPU utilization, training throughput, memory requirements, and model optimization behavior.

Understanding these relationships will help guide future decisions about model training configuration.

The benchmarking methods developed during this exercise can also support comparisons between different model architectures.

For example, a custom CNN, ResNet18, and EfficientNet-B0 may achieve different combinations of classification accuracy, inference latency, throughput, and computational cost.

Evaluating these tradeoffs will help determine which architectures are most appropriate for the satellite image classification project.

The experiment also provides a foundation for more advanced performance analysis, including GPU memory profiling and end-to-end inference benchmarking.

## Next Steps

1. Begin Exercise 8F: Visualizing Benchmark Results.
2. Plot CPU and GPU execution latency across the tested batch sizes.
3. Create a throughput comparison showing images processed per second.
4. Visualize relative GPU speedup using a bar chart.
5. Examine how latency and throughput change as workload size increases.
6. Identify batch sizes associated with the greatest measured GPU advantage.
7. Document observations and methodological limitations.
8. Continue to Exercise 8G: Final Experiment and Interpretation.

## Session Summary

Completed Exercise 8E of Notebook 02, conducting a structured CPU-versus-GPU convolution benchmark across multiple batch sizes on the NVIDIA DGX Spark.

Used reusable PyTorch benchmarking functions to collect execution latency measurements, calculate relative speedup, and determine image-processing throughput.

Organized the results in a pandas DataFrame to support visualization and interpretation.

Strengthened my understanding of workload scaling, hardware acceleration, experimental methodology, and latency-versus-throughput tradeoffs.

This session marked the transition from developing benchmarking utilities to using them in a controlled performance experiment.

**Current milestone:** Notebook 02 — Exercises 1–7 and 8A–8E completed.

**Next milestone:** Exercise 8F — Performance Visualization and Interpretation.


# Learning Log — December 20, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `02_convolutions_and_feature_maps.ipynb`  
**Phase:** 1 — Computer Vision Foundations  
**Hardware:** NVIDIA DGX Spark  
**Status:** Notebook 02 Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercises 8F and 8G of Notebook 02, focusing on visualizing CPU-versus-GPU convolution performance, interpreting benchmark results, and documenting experimental conclusions.

With these exercises completed, I have finished all eight major exercises in Notebook 02, covering convolution mathematics, filter operations, feature maps, multichannel convolution, and GPU performance benchmarking.

This session marked the completion of an important foundational stage in the satellite image classification project.

### 1. Exercise 8F — Visualizing CPU and GPU Execution Latency

Created a Matplotlib visualization comparing CPU and GPU convolutional execution latency across different batch sizes.

- Used the benchmarking DataFrame generated during Exercise 8E.
- Plotted median CPU execution latency against batch size.
- Plotted median GPU execution latency against batch size.
- Used separate lines and markers to distinguish the two computing devices.
- Added axis labels, a chart title, a legend, and grid lines.
- Examined how execution time changed as the number of images increased.

The benchmark included batch sizes of:

\[
N\in\{1,8,16,32,64\}
\]

This visualization provided a way to examine how convolutional execution time scales with increasing workloads.

It also reinforced the importance of interpreting performance trends rather than relying solely on individual measurements.

### 2. Visualizing Image Processing Throughput

Created a second visualization comparing CPU and GPU image-processing throughput.

- Plotted images processed per second against batch size.
- Compared throughput across both computing devices.
- Examined the relationship between batch size and computational efficiency.
- Reviewed the distinction between total batch latency and image-processing throughput.
- Considered how larger workloads can influence GPU utilization.

Throughput was calculated using:

\[
\boxed{\text{Throughput}=\frac{\text{Batch Size}}{\text{Execution Time in Seconds}}}
\]

This reinforced an important performance concept: a larger batch may require more total execution time while providing higher throughput.

Understanding this distinction will be useful when selecting batch sizes for CNN training and inference.

### 3. Visualizing Relative GPU Speedup

Created a bar chart showing the measured relative speedup of GPU convolution compared with CPU convolution.

- Used the speedup calculations from Exercise 8E.
- Plotted relative speedup for each tested batch size.
- Added a reference line at a speedup of 1.
- Examined how relative performance changed across workloads.
- Reviewed the interpretation of CPU-to-GPU timing ratios.

The speedup calculation was:

\[
\boxed{\text{Speedup}=\frac{T_{\text{CPU}}}{T_{\text{GPU}}}}
\]

Values greater than 1 indicate a measured GPU advantage under the benchmark's timing definitions.

Values below 1 indicate that the CPU measurement was faster.

The visualization made it easier to compare relative performance across different batch sizes.

### 4. Exercise 8G — Interpreting Benchmark Results

Completed the final analysis exercise by reviewing the benchmark results and considering the factors influencing computational performance.

The analysis addressed several research questions:

- Which batch size produced the greatest measured GPU speedup?
- How did GPU throughput change as batch size increased?
- How did CPU and GPU latency compare for smaller workloads?
- Did execution time increase proportionally with batch size?
- Why can larger batches improve throughput without reducing total latency?
- What methodological limitations could influence the interpretation of the results?

This exercise emphasized the importance of explaining observed performance behavior rather than simply identifying the faster computing device.

It also reinforced that GPU acceleration depends on workload characteristics, available parallelism, software implementation, and measurement methodology.

### 5. Reviewing Benchmarking Methodology and Limitations

Reviewed the experimental design used throughout Exercise 8.

Important considerations included:

- Using equivalent convolutional architectures on CPU and GPU.
- Maintaining consistent numerical precision.
- Using warm-up iterations before timed measurements.
- Collecting repeated measurements.
- Using median latency to reduce sensitivity to outliers.
- Accounting for asynchronous CUDA execution.
- Understanding the distinction between host-side wall-clock timing and CUDA-event timing.
- Recognizing that the main benchmark excluded host-to-device and device-to-host transfer time.

These considerations are important when evaluating whether measured performance differences reflect meaningful computational advantages.

The exercise also highlighted the distinction between benchmarking an individual convolutional operation and measuring the performance of a complete machine-learning application.

### 6. Recording Benchmark Results

Prepared the benchmark results for continued analysis and future reference.

The benchmarking DataFrame contained measurements for:

- Batch size.
- CPU execution latency.
- GPU execution latency.
- Relative speedup.
- CPU image throughput.
- GPU image throughput.

The Exercise 8 workflow also included saving these measurements to a CSV file in the project's `results/metrics/` directory.

Preserving experimental measurements alongside the notebook supports reproducibility and allows future comparisons with other GPU workloads and CNN architectures.

### 7. Completing Notebook 02

Finished the final exercises in `02_convolutions_and_feature_maps.ipynb`.

The notebook covered the progression from manually implementing convolution operations to using optimized PyTorch convolutional layers and evaluating their performance on GPU hardware.

The completed topics included:

1. Mathematical foundations of convolution.
2. Manual convolution using NumPy.
3. Reusable convolution implementations.
4. Image filtering and edge detection.
5. Stride and padding.
6. PyTorch convolutional layers.
7. Feature map visualization and ReLU activation.
8. Multiple convolutional filters.
9. Multichannel RGB convolution.
10. Convolutional parameter counts.
11. Manual numerical verification.
12. CPU and GPU convolution execution.
13. CUDA timing and synchronization.
14. Reusable benchmarking functions.
15. Batch-size performance experiments.
16. Performance visualization and interpretation.

Completing Notebook 02 established the mathematical, programming, and computational foundation required for the next stage of Project 02.

## Skills Practiced

- Visualizing benchmark results with Matplotlib
- Creating CPU-versus-GPU latency plots
- Comparing image-processing throughput
- Visualizing relative GPU speedup
- Interpreting performance scaling
- Analyzing latency and throughput tradeoffs
- Evaluating benchmarking methodology
- Identifying limitations in performance experiments
- Working with pandas DataFrames
- Documenting experimental findings
- Organizing reproducible benchmark results
- Drawing conclusions from computational experiments
- Reviewing convolutional neural-network fundamentals

## Key Takeaways

Performance visualization makes it easier to identify relationships between workload size, execution latency, and throughput.

Latency and throughput are different metrics and should be considered together when evaluating computational efficiency.

GPU acceleration is workload-dependent, and larger workloads can provide more opportunities for parallel execution.

A performance speedup ratio is meaningful only when the measurement methodology and timing boundaries are clearly understood.

Repeated measurements, warm-up procedures, and appropriate CUDA timing methods are essential for reliable GPU benchmarking.

Convolutional neural networks combine local spatial information through learned filters, producing feature maps that subsequent layers can use to identify increasingly complex patterns.

The mathematical concepts developed through manual convolution experiments directly support understanding the operations performed by PyTorch's optimized convolutional layers.

Understanding both the mathematics of convolution and its computational performance provides a stronger foundation for designing and evaluating CNN architectures.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, tensor operations, normalization, and GPU processing.

Notebook 02 extended that foundation by exploring the mathematics and implementation of convolutional neural networks.

The GPU benchmarking experiments also connected directly to Project 00, where I compared CPU and GPU performance using the NYC Yellow Taxi dataset.

Project 01 introduced PyTorch neural-network training, model architecture design, and GPU-based deep learning.

Notebook 02 brought these experiences together by combining mathematical understanding, PyTorch implementation, performance benchmarking, and experimental analysis within a computer-vision context.

The completed notebook represents a transition from studying individual operations to preparing for the development of complete image classification models.

## Relevance to Satellite Image Classification

The knowledge developed in Notebook 02 will be essential for implementing CNN architectures capable of classifying EuroSAT satellite imagery.

Convolutional layers will form the foundation of the custom CNN baseline developed later in Project 02.

Understanding feature maps, channel interactions, kernel dimensions, stride, padding, and model parameter counts will help guide architectural decisions.

The benchmarking methods developed during Exercise 8 will also support evaluation of model inference performance and computational efficiency.

As the project progresses, these concepts will be applied to real satellite images containing visual patterns associated with vegetation, agricultural fields, waterways, transportation networks, and urban development.

The ability to evaluate both classification accuracy and computational performance will become especially valuable when comparing the custom CNN against more advanced pretrained architectures.

## Next Steps

1. Begin Notebook 03: EuroSAT Dataset Exploration.
2. Obtain and inspect the EuroSAT RGB dataset.
3. Examine the dataset directory structure and class labels.
4. Investigate the number of images in each land-use category.
5. Visualize representative satellite images from different classes.
6. Examine image dimensions, color channels, and pixel distributions.
7. Investigate appropriate dataset normalization and preprocessing procedures.
8. Develop a reproducible training, validation, and testing split.
9. Prepare for building the first CNN classification baseline.

## Session Summary

Completed Exercises 8F and 8G of Notebook 02, visualizing CPU and GPU convolutional performance, examining workload scaling, and reviewing experimental methodology.

Developed experience interpreting execution latency, image-processing throughput, and relative GPU speedup across different batch sizes.

Successfully completed all eight major exercises of Notebook 02, establishing a foundation in convolution mathematics, PyTorch image processing, multichannel feature extraction, and GPU performance benchmarking.

This milestone concludes the convolutional foundations notebook and prepares the project for its next phase: exploratory analysis of real satellite imagery.

**Current milestone:** Notebook 02 — Convolutions and Feature Maps Completed.

**Next milestone:** Notebook 03 — EuroSAT Dataset Exploration.

# Learning Log — December 21, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercises 3A–3D Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercises 3A, 3B, 3C, and 3D of Notebook 03, transitioning from synthetic computer-vision experiments to exploratory data analysis of the EuroSAT satellite image dataset.

The primary objective was to establish a reproducible dataset exploration environment, inspect the structure of real satellite imagery, analyze class frequencies, and investigate visual characteristics that may influence future convolutional neural network performance.

### 1. Exercise 3A — Dataset and Environment Preparation

Created and initialized `03_eurosat_dataset_exploration.ipynb` within the existing satellite image classification project.

- Added introductory Markdown documentation outlining the notebook's objectives, research questions, and methodology.
- Established the scope of exploratory data analysis and dataset preparation.
- Imported NumPy, pandas, Matplotlib, PyTorch, torchvision, and supporting libraries.
- Reviewed the computational environment on the NVIDIA DGX Spark.
- Established a fixed random seed to support reproducibility.
- Configured paths for raw data, processed data, and visualization outputs.
- Prepared the project directory structure for dataset exploration and future model development.

This established an organized foundation for working with real-world image data.

### 2. Exercise 3B — Downloading and Loading EuroSAT

Loaded the EuroSAT RGB satellite image dataset using `torchvision.datasets.EuroSAT`.

The dataset contains:

- 27,000 labeled satellite images.
- 10 land-use and land-cover categories.
- Images measuring 64 × 64 pixels.
- Three RGB color channels.

Inspected the dataset's class names, label encodings, and directory structure.

Retrieved individual images and examined their properties using PIL and NumPy.

Converted satellite images into PyTorch tensors using `transforms.ToTensor()` and reviewed the relationship between image formats.

The original NumPy representation uses:

\[
(H,W,C)=(64,64,3)
\]

The PyTorch tensor representation uses:

\[
(C,H,W)=(3,64,64)
\]

After adding a batch dimension:

\[
\boxed{(N,C,H,W)=(1,3,64,64)}
\]

This reinforced the image representation and tensor manipulation concepts introduced in Notebooks 01 and 02.

### 3. Exercise 3C — Class Distribution Analysis

Conducted an exploratory statistical analysis of the EuroSAT class distribution.

- Extracted class labels from the dataset.
- Used Python's `Counter` to calculate class frequencies.
- Created a pandas DataFrame containing class names, indices, counts, and percentages.
- Verified that class frequencies accounted for the complete dataset.
- Calculated descriptive statistics for class counts.
- Created bar charts to visualize the distribution of images across categories.
- Investigated class imbalance and its implications for classification performance.
- Reviewed the importance of per-class evaluation metrics.

The standard EuroSAT RGB distribution includes classes containing 2,000, 2,500, or 3,000 images.

The largest-to-smallest class imbalance ratio is:

\[
IR=\frac{3000}{2000}=\boxed{1.5}
\]

This suggests relatively mild class imbalance, although the practical effect will need to be evaluated after training a classifier.

Also examined a majority-class baseline. A classifier that always predicts one of the most common categories would achieve approximately 11.11% accuracy across the full dataset.

These calculations established useful reference points for future model evaluation.

### 4. Exercise 3D — Visualizing Satellite Imagery

Performed visual exploratory data analysis using real EuroSAT image samples.

- Organized image indices by class.
- Used reproducible random sampling to select images.
- Created a visualization containing one image from each of the ten classes.
- Generated a larger grid containing five sample images per class.
- Examined variation in color, texture, geometric structure, and landscape organization.
- Developed a reusable visualization function for comparing selected classes.
- Compared potentially similar land-use categories.
- Examined individual red, green, and blue image channels.
- Calculated channel-level mean pixel intensities for an example image.
- Created a Markdown observation table to document visual characteristics and potential classification challenges.

The class comparisons focused on:

**Pasture vs. HerbaceousVegetation**

Investigated similarities in vegetation coverage, texture, color, and the organization of open landscapes.

**AnnualCrop vs. PermanentCrop**

Compared agricultural field patterns, vegetation characteristics, and potentially repeating planting structures.

**Industrial vs. Residential**

Examined building density, geometric structure, roof patterns, and surrounding transportation networks.

These comparisons provided opportunities to identify potential sources of classification ambiguity.

The actual difficulty of distinguishing these categories will be evaluated after training a model and examining its confusion matrix.

### 5. Connecting Visual Exploration to CNN Feature Extraction

Reviewed how the visual characteristics observed in satellite imagery relate to the convolutional operations studied in Notebook 02.

Convolutional filters can respond to local visual patterns, including:

- Edges and boundaries.
- Repeating geometric structures.
- Texture variations.
- Color and intensity changes.
- Spatial relationships among nearby image features.

These representations can be combined across successive convolutional layers to support land-use classification.

The visual exploration emphasized that classification involves more than identifying individual objects. A model must recognize combinations of spatial patterns that characterize different landscapes.

## Skills Practiced

- Creating structured Jupyter notebooks
- Managing project directories with `pathlib`
- Loading image datasets using torchvision
- Working with PIL, NumPy, and PyTorch image representations
- Inspecting dataset metadata and class labels
- Converting images to tensors
- Organizing class-specific image indices
- Calculating class frequencies with `Counter`
- Performing descriptive statistical analysis with pandas
- Calculating class percentages and imbalance ratios
- Creating Matplotlib bar charts
- Generating reproducible random image samples
- Building image grids and comparison figures
- Developing reusable visualization functions
- Inspecting RGB channels and pixel intensities
- Documenting exploratory observations
- Identifying potential classification challenges

## Key Takeaways

Real-world image classification begins with understanding the dataset rather than immediately training a model.

EuroSAT contains ten land-use categories represented by relatively small RGB satellite image patches.

Class labels and image formats must be correctly interpreted before building a training pipeline.

Exploratory analysis revealed that the standard EuroSAT dataset is not perfectly balanced, although its class-frequency differences are relatively modest.

Class distributions provide important context for evaluating model performance and determining whether additional imbalance-handling techniques are necessary.

Visualizing multiple images per class helps reveal within-class variation and similarities between different categories.

Potentially confusing classes can be identified through exploratory analysis, but actual classification difficulty must be verified using trained-model predictions.

Reproducible sampling and structured documentation make exploratory analysis easier to review, extend, and reproduce.

## Connection to Previous Work

Notebook 01 introduced image representation, RGB channels, normalization, and PyTorch tensor manipulation.

Notebook 02 developed the mathematical and computational foundations of convolutional neural networks, including feature maps, multichannel convolution, and GPU performance benchmarking.

Notebook 03 now applies those concepts to real satellite imagery.

The statistical analysis also connects to earlier exploratory data analysis projects involving pandas, NumPy, descriptive statistics, and data visualization.

The use of reproducible experiments and organized project outputs continues the methodology established throughout the broader data science portfolio.

## Relevance to Satellite Image Classification

The completed exercises establish the foundation for developing and evaluating CNN architectures on the EuroSAT dataset.

Understanding the class distribution will guide the creation of training, validation, and testing partitions.

Visual exploration provides initial hypotheses about which image features may be useful for classification and which class pairs may be difficult to distinguish.

The observations will also inform later error analysis, particularly when examining confusion matrices and per-class evaluation metrics.

By combining statistical and visual exploratory analysis, the project is better prepared for reproducible data preprocessing and model development.

## Next Steps

1. Begin Exercise 3E: Pixel and Channel Statistics.
2. Investigate the distribution of pixel-intensity values.
3. Calculate descriptive statistics for RGB channels.
4. Visualize channel distributions using histograms.
5. Examine image-level brightness and color characteristics.
6. Investigate differences in pixel distributions across land-use classes.
7. Continue to Exercise 3F: Normalization and Preprocessing.
8. Prepare for reproducible train, validation, and test splits.

## Session Summary

Completed Exercises 3A–3D of Notebook 03, establishing the EuroSAT dataset environment and conducting the first stages of exploratory analysis.

Loaded and inspected 27,000 satellite images, analyzed class frequencies and imbalance, visualized representative images from all ten categories, and explored potentially confusing class pairs.

Strengthened practical skills in dataset management, statistical analysis, image visualization, and exploratory interpretation.

This session marked the transition from studying convolutional neural networks using synthetic examples to analyzing real-world satellite imagery in preparation for model training.

**Current milestone:** Notebook 03 — Exercises 3A through 3D completed.

**Next milestone:** Exercise 3E — Pixel and Channel Statistics.

# Learning Log — December 21, 2026 (Additional Session)

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 3E Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 3E of Notebook 03, focusing on quantitative analysis of pixel intensities, RGB channel distributions, image brightness, and intensity variation within the EuroSAT satellite image dataset.

This session built upon Exercises 3A–3D, which established the dataset environment, explored class frequencies, and investigated the visual characteristics of EuroSAT's ten land-use categories.

The primary objective was to move beyond visual inspection and develop a statistical understanding of image characteristics that may influence convolutional neural network training and preprocessing.

### 1. Analyzing Individual Image Statistics

Examined the numerical properties of individual EuroSAT RGB images.

- Converted satellite imagery from PIL images to NumPy arrays.
- Scaled 8-bit pixel values into the range from 0 to 1.
- Investigated image dimensions and RGB channel organization.
- Calculated channel-level means and standard deviations.
- Examined minimum and maximum pixel intensities.
- Reviewed how image statistics describe color distributions and intensity variation.

For each RGB channel, the mean was calculated using:

\[
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i
\]

The population standard deviation was calculated using:

\[
\sigma=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2}
\]

This reinforced the application of descriptive statistics to multidimensional image data.

### 2. Visualizing RGB Intensity Distributions

Investigated the distributions of pixel intensities within individual RGB channels.

- Created channel-specific intensity histograms.
- Compared the distributions of red, green, and blue pixel values.
- Examined differences in channel intensity and variability.
- Reviewed how pixel-intensity distributions influence the appearance of satellite imagery.
- Considered the limitations of histograms, which describe intensity frequencies without preserving spatial information.

This demonstrated that images can have similar overall color distributions while containing very different spatial patterns.

### 3. Estimating Dataset-Level RGB Statistics

Used reproducible sampling to investigate the statistical characteristics of the EuroSAT dataset.

- Selected a class-balanced exploratory sample of 2,000 images.
- Used 200 images from each of the ten categories.
- Accumulated channel sums and squared sums.
- Calculated aggregate RGB means and standard deviations.
- Used NumPy and pandas to organize statistical results.
- Distinguished exploratory dataset statistics from training-specific normalization parameters.

This experiment provided estimates of RGB intensity characteristics across the sampled satellite imagery.

An important methodological consideration was that the class-balanced sample does not reproduce the original dataset's class proportions exactly.

The resulting statistics are therefore useful for exploratory analysis but should not automatically be adopted as final model normalization parameters.

### 4. Comparing RGB Intensities Across Land-Use Classes

Created a grouped bar chart comparing mean red, green, and blue pixel intensities across all ten EuroSAT categories.

The visualization revealed several notable patterns.

**Industrial**

Industrial images exhibited high average RGB intensities, with the blue channel having the highest mean among the three channels.

**AnnualCrop**

AnnualCrop images exhibited relatively high RGB intensities, with the red channel slightly exceeding green and blue.

**Forest**

Forest images showed comparatively low RGB intensities, particularly in the red channel.

**PermanentCrop**

PermanentCrop exhibited relatively high and closely grouped RGB channel means.

**River and SeaLake**

Both categories exhibited lower red-channel intensity relative to their blue-channel intensity.

Several categories also showed overlapping RGB statistics, suggesting that mean color intensity alone may not provide sufficient information for reliable classification.

### 5. Analyzing Image-Level Brightness

Created box plots comparing average image intensity across EuroSAT classes.

The analysis revealed that Industrial and AnnualCrop had among the highest central image-intensity values.

Forest and SeaLake exhibited comparatively low overall image brightness.

The box plots also highlighted differences in within-class variation.

AnnualCrop showed a broad range of image brightness values, while PermanentCrop and Industrial also exhibited considerable variability.

Forest displayed a comparatively narrow brightness distribution.

These observations demonstrated that images within the same land-use category may differ in illumination, surface characteristics, and overall intensity.

The substantial overlap between several class distributions reinforced that brightness alone is unlikely to distinguish all ten categories.

### 6. Analyzing Image Intensity Variation

Created box plots comparing image-level pixel-intensity standard deviations across the ten classes.

Industrial exhibited the highest median intensity variation, approximately 0.16, based on the visualization.

AnnualCrop also exhibited relatively high intensity variation, with a median near 0.12.

Forest and HerbaceousVegetation displayed comparatively low median intensity variation.

Industrial images showed a relatively broad distribution of pixel-intensity variability, potentially reflecting differences among buildings, pavement, shadows, and surrounding vegetation.

These observations were interpreted cautiously because image-wide pixel standard deviation measures the variation in pixel values rather than the spatial arrangement of image features.

A higher standard deviation does not necessarily indicate greater visual or geometric complexity.

### 7. Documenting Statistical Observations

Completed a structured observation table documenting the major findings from the statistical analysis.

The observations addressed:

- RGB channel intensity differences.
- Class-level brightness comparisons.
- Within-class brightness variation.
- Differences in image-level pixel variability.
- Overlapping statistical characteristics across categories.
- Potential implications for CNN feature extraction.
- Limitations of descriptive image statistics.
- Considerations for image normalization and preprocessing.

This provided a documented connection between exploratory findings and future model-development decisions.

## Skills Practiced

- Quantitative exploratory image analysis
- Working with RGB image arrays
- Scaling pixel intensities to the range from 0 to 1
- Calculating means and standard deviations
- Creating channel-level intensity histograms
- Reproducible stratified sampling for EDA
- Aggregating numerical statistics across images
- Using NumPy for efficient multidimensional calculations
- Organizing results with pandas
- Grouping observations by land-use category
- Creating grouped bar charts
- Interpreting box plots
- Comparing image brightness distributions
- Investigating within-class statistical variation
- Documenting research findings
- Identifying preprocessing considerations and potential data leakage

## Key Takeaways

Satellite images can be analyzed statistically by treating their RGB channels as numerical arrays.

Mean pixel intensity provides a simple measure of average channel brightness, while standard deviation describes variation in pixel values.

EuroSAT classes exhibit measurable differences in their RGB intensity distributions.

Industrial and AnnualCrop images tend to exhibit relatively high average intensities, while Forest and SeaLake images are generally darker.

Industrial images exhibit comparatively high pixel-intensity variation, while Forest images are more consistent in their overall intensity distributions.

Several classes contain overlapping brightness and color distributions, demonstrating that image-level statistics alone cannot fully describe the visual characteristics necessary for classification.

Convolutional neural networks can learn spatial relationships, textures, boundaries, and geometric patterns that are not captured by simple statistical summaries.

Exploratory statistics are useful for understanding the dataset, but normalization parameters must be estimated using training data only to avoid information leakage.

## Connection to Previous Work

Exercise 3C investigated class frequencies, class imbalance, and descriptive statistics associated with dataset labels.

Exercise 3D explored representative images, RGB channel appearances, and potentially confusing land-use categories.

Today's exercise expanded that analysis by quantifying the statistical characteristics of pixel intensities and comparing those measurements across classes.

This also reinforced concepts developed in previous statistics and exploratory data analysis projects involving means, standard deviations, grouped summaries, and distribution visualization.

Notebook 02 introduced convolutional feature extraction and multichannel image processing.

The statistical differences investigated today provide additional context for understanding the information available to convolutional filters when processing RGB satellite imagery.

## Relevance to Satellite Image Classification

The findings from Exercise 3E will inform future preprocessing and CNN development.

Differences in channel distributions suggest that channel-wise normalization may be useful when preparing image tensors for neural-network training.

The overlap among brightness distributions reinforces the importance of learning spatial characteristics rather than relying exclusively on image-level color statistics.

Understanding within-class variability is also important for evaluating model generalization.

Future experiments will investigate whether the CNN can distinguish categories that exhibit similar RGB statistics but different geometric structures.

The statistical analysis also establishes a foundation for more advanced remote-sensing applications, including the eventual investigation of multispectral imagery.

## Next Steps

1. Begin Exercise 3F: Normalization and Preprocessing.
2. Review the difference between pixel scaling and channel-wise standardization.
3. Investigate PyTorch image transformations.
4. Explore normalization using RGB channel means and standard deviations.
5. Compare image tensors before and after normalization.
6. Investigate appropriate data augmentation techniques.
7. Prepare a reproducible preprocessing pipeline.
8. Establish final training-set normalization parameters after creating dataset splits in Exercise 3G.

## Session Summary

Completed Exercise 3E of Notebook 03, performing statistical analysis of EuroSAT pixel-intensity distributions and RGB channel characteristics.

Estimated dataset-level statistics using reproducible sampling, visualized class-level RGB means, investigated brightness and intensity variation, and documented findings relevant to future CNN preprocessing.

The analysis demonstrated that EuroSAT land-use categories exhibit measurable statistical differences while also sharing overlapping image characteristics.

Strengthened practical skills in statistical image analysis, exploratory visualization, numerical aggregation, and research interpretation.

This session advanced Project 02 from visual exploratory analysis toward quantitative dataset characterization and preprocessing preparation.

**Current milestone:** Notebook 03 — Exercises 3A through 3E completed.

**Next milestone:** Exercise 3F — Image Normalization and Preprocessing.

# Learning Log — December 21, 2026 (Additional Session)

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Status:** In Progress — Exercise 3F Completed

## Today's Progress

Continued working on Project 02 of my 12-month data science and machine-learning portfolio development plan.

Completed Exercise 3F of Notebook 03, focusing on image normalization, preprocessing transformations, and data augmentation for the EuroSAT RGB satellite image dataset.

This session built upon Exercise 3E, where I investigated RGB channel distributions, pixel-intensity statistics, image brightness, and variation across land-use classes.

The primary objective was to understand how image preprocessing changes the numerical representation of satellite imagery and to develop reusable transformation pipelines for future CNN training and evaluation.

### 1. Understanding Pixel Scaling and Standardization

Reviewed the distinction between scaling raw pixel intensities and standardizing RGB channels.

- Examined how 8-bit RGB pixel values are represented in the interval from 0 to 255.
- Used `transforms.ToTensor()` to convert PIL images into floating-point PyTorch tensors.
- Reviewed how pixel scaling converts intensity values into the range from 0 to 1.
- Investigated channel-wise standardization using means and standard deviations.
- Examined why standardized pixel values can be negative or greater than 1.

The pixel-scaling formula is:

\[
x_{\text{scaled}}=\frac{x_{\text{raw}}}{255}
\]

Channel-wise standardization follows:

\[
z_c=\frac{x_c-\mu_c}{\sigma_c}
\]

Where \(\mu_c\) and \(\sigma_c\) represent the mean and standard deviation associated with a particular RGB channel.

This reinforced that scaling and standardization serve different purposes.

### 2. Applying Channel-Wise Normalization

Used PyTorch's `transforms.Normalize()` to standardize a EuroSAT image.

- Retrieved exploratory RGB means and standard deviations calculated during Exercise 3E.
- Constructed a channel-wise normalization transform.
- Applied the transformation to a scaled image tensor.
- Inspected the resulting tensor dimensions and numerical ranges.
- Compared channel means and standard deviations before and after normalization.

The experiment demonstrated that normalization changes pixel values without changing the image's spatial dimensions.

An RGB image tensor retained the shape:

\[
\boxed{(3,64,64)}
\]

An important observation was that a single image does not necessarily have a mean of zero and a standard deviation of one after applying dataset-level normalization parameters.

The normalized distribution depends on the statistics used and the characteristics of the individual image.

### 3. Visualizing and Reversing Normalization

Investigated how normalized image tensors should be handled when creating visualizations.

- Compared original scaled images with standardized tensors.
- Examined why directly displaying standardized RGB values may produce misleading visual results.
- Reviewed how clipping standardized values affects the displayed image.
- Implemented the inverse of channel-wise standardization.
- Reconstructed displayable RGB values from normalized tensors.
- Verified the reconstruction using `torch.allclose()`.

The inverse normalization formula is:

\[
\boxed{x_c=z_c\sigma_c+\mu_c}
\]

This demonstrated how standardized tensors can be converted back into their original numerical scale for visualization.

The technique will be useful later when examining model predictions, misclassified images, and augmented training samples.

### 4. Understanding Data Augmentation

Investigated how data augmentation can introduce variation into training images while preserving their class labels.

Reviewed the purpose of augmentation in improving model generalization and reducing reliance on specific image orientations or appearances.

The exercise introduced several techniques:

- Random horizontal flipping.
- Random vertical flipping.
- Rotations by multiples of 90 degrees.
- Mild brightness adjustments.
- Contrast adjustments.
- Saturation adjustments.
- Small hue adjustments.

Discussed why geometric augmentations are often appropriate for land-use classification, where the orientation of a landscape generally does not determine its category.

Also reviewed why some transformations may be unsuitable for particular remote-sensing applications, especially when geographic orientation or calibrated spectral information must be preserved.

### 5. Implementing Geometric Augmentation

Created a reusable geometric augmentation pipeline using torchvision.

- Used `transforms.RandomHorizontalFlip()` to introduce horizontal orientation variation.
- Used `transforms.RandomVerticalFlip()` for vertical flipping.
- Implemented a custom transformation for rotations by multiples of 90 degrees.
- Combined transformations using `transforms.Compose()`.
- Applied the pipeline repeatedly to an individual EuroSAT image.
- Visualized multiple augmented versions of the same source image.

This experiment demonstrated how stochastic transformations can generate different training examples from an existing image.

The transformations preserved the original 64 × 64 spatial dimensions.

### 6. Exploring Color Augmentation

Investigated the use of `transforms.ColorJitter()` for modifying image appearance.

- Applied controlled brightness adjustments.
- Experimented with contrast variation.
- Introduced mild saturation changes.
- Investigated small hue adjustments.
- Generated and visualized multiple altered versions of the same satellite image.

The experiment demonstrated how color augmentation changes pixel intensities while preserving the image's general spatial structure.

An important limitation is that color jitter is not necessarily a physically accurate simulation of atmospheric conditions or satellite sensor behavior.

Consequently, augmentation choices will need to be evaluated experimentally when training the CNN.

### 7. Building Training and Evaluation Pipelines

Created separate preprocessing pipelines for training and evaluation.

The training pipeline included stochastic geometric augmentation, tensor conversion, and channel-wise normalization.

The evaluation pipeline included deterministic tensor conversion and normalization without random augmentation.

This distinction is important because evaluation results should reflect consistent processing of validation and test images.

Used `transforms.Compose()` to organize transformations into reusable sequences.

### 8. Developing a Reusable Transformation Function

Implemented a `build_transforms()` function that accepts RGB means and standard deviations and returns training and evaluation pipelines.

- Defined a reusable function interface.
- Added checks for the expected number of RGB channel statistics.
- Verified that standard deviations were positive.
- Constructed training transformations with augmentation.
- Constructed deterministic evaluation transformations.
- Tested the resulting pipelines on EuroSAT images.
- Verified the output tensor dimensions.

This established a preprocessing utility that can be reused after calculating the correct training-set normalization parameters.

### 9. Understanding Data Leakage Prevention

Reviewed an important methodological distinction between exploratory statistics and model-training preprocessing parameters.

The RGB statistics calculated in Exercise 3E were obtained from an exploratory sample containing images drawn from the dataset before partitioning.

Those statistics were appropriate for demonstrating normalization but should not be used as the final normalization parameters for training and evaluation.

The correct workflow will be:

1. Create reproducible training, validation, and test partitions.
2. Calculate RGB means and standard deviations using training images only.
3. Construct preprocessing pipelines using those training-derived statistics.
4. Apply the same normalization parameters to all three partitions.
5. Restrict stochastic data augmentation to the training pipeline.

This approach prevents validation and test data from influencing the fitted preprocessing parameters.

### 10. Comparing Preprocessing Outcomes

Completed a final experiment comparing scaled, normalized, and augmented image representations.

- Generated a scaled image tensor.
- Applied channel-wise normalization.
- Applied stochastic augmentation and normalization.
- Reconstructed normalized images for visualization.
- Compared the resulting image appearances.
- Reviewed the relationship between numerical preprocessing and image visualization.

Used the previously established `SAVE_OUTPUTS` approach to control whether generated figures were written to disk.

This provided a practical method for experimenting without unnecessarily overwriting saved results.

## Skills Practiced

- RGB pixel scaling
- Channel-wise standardization
- PyTorch `transforms.ToTensor()`
- PyTorch `transforms.Normalize()`
- Calculating and interpreting normalized tensor statistics
- Inverse normalization
- Tensor broadcasting
- Numerical validation using `torch.allclose()`
- Image visualization with Matplotlib
- Horizontal and vertical image flipping
- Right-angle image rotation
- Color augmentation using `transforms.ColorJitter()`
- Building reusable transformation pipelines
- Developing custom torchvision transformations
- Constructing Python preprocessing functions
- Separating training and evaluation transforms
- Understanding preprocessing-related data leakage
- Managing optional output saving in Jupyter notebooks

## Key Takeaways

Pixel scaling and channel-wise standardization are distinct preprocessing operations.

Scaling converts RGB intensities into a consistent numerical range, while standardization centers and rescales values using channel-specific statistics.

Standardized images can contain negative pixel values and values greater than one.

Normalization changes the numerical representation of images without changing their spatial dimensions.

Inverse normalization is useful when visualizing tensors that have been standardized for model input.

Data augmentation introduces controlled variations that may help neural networks generalize beyond the exact images observed during training.

Geometric transformations such as flips and right-angle rotations are reasonable initial augmentation candidates for EuroSAT land-use classification.

Training and evaluation pipelines should be separated so that stochastic augmentation does not introduce unnecessary variability into evaluation.

Reusable preprocessing functions improve code organization and support reproducible experimentation.

Final normalization parameters must be calculated exclusively from the training partition to avoid information leakage.

## Connection to Previous Work

Exercise 3E introduced the statistical properties of EuroSAT RGB imagery, including means, standard deviations, and channel-intensity distributions.

Today's exercise applied those concepts to actual image transformations.

Notebook 01 introduced image representation and tensor conversion, while Notebook 02 developed the foundations of convolutional neural networks and multichannel image processing.

Exercise 3F extended this knowledge by investigating how images should be prepared before entering a CNN.

The work also connected to Project 01, where preprocessing, model training, validation, and evaluation procedures were important components of the machine-learning workflow.

## Relevance to Satellite Image Classification

Preprocessing will play an important role in training CNN architectures on EuroSAT.

Channel-wise normalization can help establish consistent input scales for model optimization.

Data augmentation may improve generalization by exposing models to plausible variations of satellite imagery.

The reusable preprocessing pipelines developed during this exercise will support experiments involving custom CNNs and potentially pretrained architectures.

The separation between training and evaluation transforms will also help ensure that validation and test results remain meaningful.

Understanding the relationship between preprocessing, statistical estimation, and data leakage provides a foundation for reproducible model development.

## Next Steps

1. Begin Exercise 3G: Train/Validation/Test Splitting.
2. Establish reproducible dataset partitions.
3. Use stratified splitting to preserve class proportions.
4. Verify that the partitions are mutually exclusive.
5. Investigate the class distributions within each partition.
6. Calculate RGB means and standard deviations using training images only.
7. Rebuild the preprocessing pipelines using training-derived statistics.
8. Prepare for Exercise 3H: PyTorch DataLoaders and Batch Inspection.

## Session Summary

Completed Exercise 3F of Notebook 03, investigating image scaling, normalization, augmentation, and reusable preprocessing pipelines.

Developed practical experience applying and reversing channel-wise standardization, experimenting with geometric and color transformations, and organizing separate training and evaluation preprocessing workflows.

Strengthened my understanding of preprocessing reproducibility and the importance of preventing information leakage.

This session established the transformation framework needed for the next stage of Project 02: reproducible dataset partitioning and preparation for CNN training.

**Current milestone:** Notebook 03 — Exercises 3A through 3F completed.

**Next milestone:** Exercise 3G — Train/Validation/Test Splitting and Training-Derived Normalization.

# Learning Log — December 23, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** PyTorch, torchvision, NumPy, pandas, scikit-learn  
**Status:** Exercise 3G Completed — 7 of 9 Notebook Exercises Complete

---

## 1. Today's Objectives

Continued developing Project 02 of my data science and machine-learning portfolio.

Completed **Exercise 3G — Train/Validation/Test Splitting and Training-Set Normalization**, focusing on reproducible dataset partitioning, statistical validation, data leakage prevention, and preparing EuroSAT satellite imagery for CNN training.

Previous exercises established the foundations for working with the EuroSAT dataset:

- **3A–3B:** Dataset preparation, loading, and inspection.
- **3C:** Class distribution analysis.
- **3D:** Satellite image visualization.
- **3E:** RGB pixel statistics and intensity distributions.
- **3F:** Image normalization, preprocessing, and augmentation.

Exercise 3G brought these concepts together into a reproducible data preparation workflow.

The primary objective was to divide the dataset into training, validation, and test partitions while preserving class proportions, preventing sample overlap, and ensuring normalization statistics were calculated exclusively from training data.

---

## 2. Creating Reproducible Dataset Partitions

Used scikit-learn's `train_test_split()` to divide the 27,000-image EuroSAT dataset into three partitions.

Selected the following proportions:

| Partition | Percentage | Images |
|---|---:|---:|
| Training | 70% | 18,900 |
| Validation | 15% | 4,050 |
| Test | 15% | 4,050 |
| **Total** | **100%** | **27,000** |

Implemented the splitting procedure using a fixed random seed:

```python
SEED = 42
```

This provides reproducibility when the same dataset ordering and splitting configuration are used.

The procedure involved two sequential splits.

First, separated 70% of the dataset for training and reserved the remaining 30% as a temporary partition.

Next, divided the temporary partition equally into validation and test datasets.

The resulting proportions were:

\[
\boxed{70\% \text{ Training} \; / \; 15\% \text{ Validation} \; / \; 15\% \text{ Test}}
\]

### Concepts Reinforced

**Training data** is used to optimize the neural network's parameters through gradient descent.

**Validation data** supports model selection, hyperparameter tuning, and monitoring generalization during development.

**Test data** is reserved for evaluating the selected model after development decisions have been finalized.

This separation is essential for obtaining meaningful estimates of model performance.

---

## 3. Implementing Stratified Sampling

Used the `stratify` parameter in `train_test_split()` to preserve class proportions across partitions.

EuroSAT contains ten land-use categories with different numbers of images.

The original dataset includes classes with 2,000, 2,500, or 3,000 images.

Without stratification, random sampling could introduce unnecessary differences in class representation.

Stratified splitting maintains approximately the same relative class frequencies across training, validation, and test datasets.

For example, a class containing 3,000 images would contribute approximately:

- 2,100 training images.
- 450 validation images.
- 450 test images.

This approach provides a more consistent basis for comparing model performance across partitions.

### Key Takeaway

Stratification controls class proportions, but it does not guarantee that all other statistical or geographic characteristics are distributed equally.

It also does not eliminate the possibility of geographic similarity between images in different partitions.

---

## 4. Verifying Dataset Integrity

Performed several checks to verify the correctness of the splitting procedure.

### Partition Size Verification

Confirmed that the total number of assigned images matched the original dataset size:

\[
18,900 + 4,050 + 4,050 = 27,000
\]

### Checking for Overlapping Indices

Converted the partition indices into Python sets and examined their intersections.

The goal was to confirm:

\[
Train \cap Validation = \varnothing
\]

\[
Train \cap Test = \varnothing
\]

\[
Validation \cap Test = \varnothing
\]

Used `set.isdisjoint()` to verify that the partitions did not share dataset indices.

### Coverage Verification

Checked that the union of the three partitions contained every original dataset index.

\[
Train \cup Validation \cup Test = Dataset
\]

Also used Python assertions to validate partition sizes, index uniqueness, and complete dataset coverage.

### Key Takeaway

Dataset splitting should be verified rather than assumed to be correct.

These checks help prevent duplicate index assignments and accidental direct sample leakage between partitions.

However, they do not independently detect duplicate image content or geographically overlapping scenes.

---

## 5. Analyzing Class Distributions Across Partitions

Used NumPy, pandas, and Python's `Counter` to examine class frequencies within each partition.

Created a DataFrame containing class counts for training, validation, and testing.

Converted the counts into percentages to compare partitions of different sizes.

Generated a grouped bar chart visualizing the relative representation of each EuroSAT class.

This provided an opportunity to confirm that the stratified splitting procedure preserved approximately equal class proportions.

### Why This Matters

A model's evaluation metrics can be affected by the composition of the dataset.

Maintaining consistent class proportions helps reduce unnecessary differences between the training and evaluation distributions.

This is especially relevant for multiclass classification, where some categories contain fewer observations than others.

---

## 6. Calculating Training-Set RGB Normalization Statistics

One of the most important tasks in Exercise 3G was calculating the final RGB normalization parameters.

In Exercise 3E, I had previously estimated RGB means and standard deviations using a class-balanced exploratory sample.

Those values were appropriate for understanding the dataset and demonstrating normalization.

However, because the exploratory sample was selected before splitting the dataset, those statistics were not suitable as final training normalization parameters.

### Training-Only Statistical Estimation

Calculated RGB means and standard deviations using the 18,900 training images exclusively.

Each EuroSAT image contains:

\[
64 \times 64 = 4,096
\]

pixel positions.

Therefore, the training partition contains:

\[
18,900 \times 4,096
\]

\[
\boxed{77,414,400 \text{ pixel positions per channel}}
\]

Used NumPy arrays to accumulate channel sums and squared sums.

The mean for each channel was calculated using:

\[
\mu_c = \frac{1}{N}\sum_{i=1}^{N}x_{i,c}
\]

The variance was calculated using:

\[
\sigma_c^2 = E[X_c^2] - E[X_c]^2
\]

And the standard deviation:

\[
\sigma_c = \sqrt{\sigma_c^2}
\]

Used `float64` accumulation to reduce numerical precision errors.

### Statistical Validation

Verified that:

- Three RGB mean values were calculated.
- Three RGB standard deviations were calculated.
- All values were finite.
- All standard deviations were positive.

The resulting statistics provide the normalization parameters for the initial CNN training pipeline.

### Key Takeaway

**Preprocessing parameters must be estimated exclusively from training data.**

Validation and test images should not influence the values used to normalize model inputs.

This helps prevent data leakage and supports more reliable evaluation.

---

## 7. Comparing Exploratory and Training Statistics

Compared the exploratory RGB statistics calculated in Exercise 3E with the training-only statistics calculated in Exercise 3G.

This reinforced the distinction between exploratory data analysis and fitting preprocessing parameters.

Exploratory statistics describe characteristics of the broader dataset or a selected sample.

Training-derived statistics become part of the model's fitted preprocessing configuration.

Even when the numerical differences between these estimates are small, their methodological roles remain different.

For final training, validation, and testing, the same training-derived normalization parameters should be applied consistently.

---

## 8. Constructing Final Preprocessing Pipelines

Reused the `build_transforms()` function developed during Exercise 3F.

The function accepts RGB means and standard deviations and constructs separate training and evaluation transformations.

### Training Pipeline

The training pipeline includes:

1. Random horizontal flipping.
2. Random vertical flipping.
3. Random rotations by multiples of 90 degrees.
4. Conversion to PyTorch tensors.
5. Channel-wise normalization.

Stochastic geometric augmentation introduces orientation variations intended to improve generalization.

### Validation and Test Pipeline

The evaluation pipeline includes:

1. Conversion to PyTorch tensors.
2. Channel-wise normalization.

Random augmentations are excluded to ensure consistent evaluation behavior.

Both pipelines use the same training-derived RGB normalization statistics.

### Key Takeaway

Separating training and evaluation transformations helps maintain reproducible and consistent model evaluation.

---

## 9. Creating Transformed Dataset Objects

Implemented a custom PyTorch dataset wrapper named `TransformedSubset`.

The wrapper associates a subset of image indices with a specific preprocessing pipeline.

It maintains references to:

- The original EuroSAT dataset.
- The image indices assigned to a partition.
- The transformation applied when retrieving an image.

Created three dataset objects:

```python
train_dataset
val_dataset
test_dataset
```

Each object uses the correct partition indices and preprocessing configuration.

The training dataset applies augmentation and normalization.

The validation and test datasets apply deterministic normalization.

### Verification

Checked the lengths of the resulting datasets and inspected transformed image tensors.

The expected image tensor shape is:

```python
torch.Size([3, 64, 64])
```

Verified that evaluation transformations produce identical results when applied repeatedly to the same image.

### Key Takeaway

A reusable dataset wrapper makes it possible to apply different transformations to separate partitions without modifying the original dataset globally.

This design will also simplify the construction of DataLoaders in the next exercise.

---

## 10. Saving the Dataset Configuration

Prepared a dataset manifest identifying each image's assigned partition.

The manifest includes:

- Original dataset index.
- Class label.
- Class name.
- Partition assignment.
- Relative image path.

Also created a normalization configuration containing:

- Dataset information.
- Random seed.
- Partition proportions.
- Training-derived RGB means.
- Training-derived RGB standard deviations.
- Class names.
- Normalization source.

The intended output files are:

```text
results/
└── metrics/
    ├── eurosat_split_manifest.csv
    └── eurosat_normalization.json
```

These files provide a reproducible record of the data preparation configuration.

Continued using the `SAVE_OUTPUTS` convention established in previous exercises to control unnecessary file writes.

Because these configuration files are required for reproducing future experiments, they should be preserved and updated whenever the splitting or preprocessing configuration changes.

---

## 11. Remote-Sensing Considerations

Reviewed an important limitation of random stratified splitting when working with satellite imagery.

Satellite images obtained from geographically nearby locations may contain similar structures, vegetation patterns, or environmental characteristics.

Consequently, even when indexed images do not overlap between partitions, geographic similarity may remain.

This could result in evaluation performance that does not fully represent the model's ability to generalize to geographically unfamiliar regions.

EuroSAT's standard dataset interface does not provide the geographic grouping information needed for an immediate location-aware split.

A future extension could investigate geographic generalization using additional location metadata or a dataset designed for geographically independent evaluation.

This limitation will be documented when reporting final model performance.

---

## 12. Skills Practiced

### Dataset Management
- Reproducible dataset partitioning
- Stratified sampling
- Managing NumPy index arrays
- Constructing custom PyTorch datasets
- Associating preprocessing with dataset partitions

### Statistical Analysis
- Calculating class frequencies
- Comparing class percentages
- Estimating RGB means and standard deviations
- Accumulating statistics across large image collections
- Understanding training-specific statistical estimation

### Python and PyTorch
- `train_test_split()`
- `numpy.arange()`
- NumPy array indexing
- Python sets and intersections
- `set.isdisjoint()`
- Assertions
- `collections.Counter`
- pandas DataFrames
- Custom `torch.utils.data.Dataset` implementations
- torchvision transforms

### Machine-Learning Methodology
- Training, validation, and test separation
- Data leakage prevention
- Reproducibility
- Partition integrity verification
- Training-only preprocessing
- Deterministic evaluation
- Experiment configuration management

---

## 13. Key Takeaways

Dataset partitioning is a fundamental part of reliable machine-learning experimentation.

Training, validation, and test datasets serve distinct purposes and must be handled appropriately.

Stratified splitting helps preserve class proportions across partitions.

Reproducible random seeds allow dataset assignments to be regenerated when the dataset and splitting procedure remain unchanged.

Partition integrity should be verified through assertions and overlap checks.

Training-only normalization prevents evaluation data from influencing fitted preprocessing parameters.

Training and evaluation pipelines should use the same normalization values but different augmentation behavior.

Custom PyTorch dataset wrappers provide a flexible approach to managing partition-specific transformations.

Saving partition manifests and normalization parameters improves experiment reproducibility.

Random stratified splitting does not guarantee geographic independence, which is an important limitation for remote-sensing classification.

---

## 14. Connection to Previous Projects

### Project 01 — Deep Learning for Tabular Data

In Project 01, I worked with time-series data and used chronological splitting to prevent future observations from influencing earlier training periods.

The same underlying concern applies here: preventing information leakage between training and evaluation.

However, the splitting strategy differs because EuroSAT is an image classification dataset rather than a time-series forecasting problem.

### Project 02 — Notebook 02

Notebook 02 established the mathematical foundations of convolution and PyTorch CNN operations.

The dataset partitions and preprocessing pipelines developed today will eventually provide the image tensors used by those convolutional layers.

### Project 02 — Exercises 3E and 3F

Exercise 3E provided a statistical understanding of EuroSAT RGB imagery.

Exercise 3F introduced normalization, augmentation, and reusable transformations.

Exercise 3G connected these concepts into a training-ready data preparation workflow.

---

## 15. Relevance to Future CNN Development

The dataset preparation completed today establishes the foundation for training and evaluating convolutional neural networks.

The prepared dataset partitions will support:

- Custom CNN training.
- Validation-based model selection.
- Early stopping.
- Hyperparameter tuning.
- Model comparison.
- Per-class performance evaluation.
- Confusion matrix analysis.
- Final held-out test evaluation.

The reproducible preprocessing configuration will also support comparisons between different architectures.

These practices are important for producing meaningful results in a professional machine-learning portfolio and for future graduate-level AI research.

---

## 16. Next Steps

**Exercise 3H — PyTorch DataLoaders**

The next exercise will focus on constructing efficient data-loading pipelines.

Planned tasks include:

1. Creating training, validation, and test DataLoaders.
2. Understanding batching and shuffling.
3. Configuring worker processes.
4. Investigating `pin_memory` and device transfers.
5. Inspecting complete batches of satellite images.
6. Verifying batch dimensions and label values.
7. Exploring reproducible DataLoader behavior.
8. Benchmarking data-loading performance on the NVIDIA DGX Spark.
9. Preparing the DataLoaders for CNN training.

After Exercise 3H, the remaining notebook work will focus on reviewing and documenting the complete dataset preparation process.

---

## Session Summary

Completed Exercise 3G of Notebook 03, establishing reproducible training, validation, and test partitions for the EuroSAT RGB dataset.

Created stratified splits, verified partition integrity, analyzed class distributions, and calculated final RGB normalization parameters using training images exclusively.

Developed reusable dataset objects with separate training and evaluation transformations.

Strengthened my understanding of data leakage prevention, statistical preprocessing, reproducibility, and reliable model evaluation.

This session represented a transition from exploratory dataset analysis to constructing the data pipeline required for CNN training.

**Current milestone:** Notebook 03 — Exercises 3A through 3G completed.

**Next milestone:** Exercise 3H — PyTorch DataLoaders and Batch Inspection.

# Learning Log — December 24, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, torchvision, NumPy, pandas, Matplotlib  
**Status:** Exercise 3H Completed — 8 of 9 Notebook Exercises Complete

---

## 1. Today's Objectives

Continued working on Project 02 of my data science and machine-learning portfolio development plan.

Completed **Exercise 3H — PyTorch DataLoaders, Batching, and GPU Data Preparation**, focusing on constructing efficient data-loading pipelines for training, validating, and evaluating convolutional neural networks.

Previous exercises established the EuroSAT dataset, explored its statistical characteristics, created reproducible dataset partitions, and developed preprocessing pipelines.

Today's objective was to connect those prepared datasets to PyTorch's data-loading infrastructure and investigate how batches of satellite images are retrieved, organized, and transferred to the GPU.

The exercise also introduced performance considerations involving multiprocessing, pinned memory, and reproducible data loading.

---

## 2. Understanding PyTorch Datasets and DataLoaders

Reviewed the distinction between PyTorch's `Dataset` and `DataLoader` abstractions.

A **Dataset** defines how individual examples are retrieved.

For example:

```python
image, label = train_dataset[0]
```

A **DataLoader** determines how those examples are organized and delivered during model training.

Its responsibilities include:

- Grouping images into batches.
- Controlling sample ordering.
- Shuffling training examples.
- Supporting parallel data loading.
- Combining individual samples into tensors.
- Preparing data for subsequent GPU processing.

This separation provides a reusable architecture in which the same dataset can be loaded using different batch sizes and performance configurations.

### Key Takeaway

Datasets define individual observations, while DataLoaders manage how those observations are retrieved and grouped for computation.

---

## 3. Creating Training, Validation, and Test DataLoaders

Constructed DataLoaders for the three dataset partitions created in Exercise 3G.

The prepared EuroSAT dataset contains:

| Partition | Images | Percentage |
|---|---:|---:|
| Training | 18,900 | 70% |
| Validation | 4,050 | 15% |
| Test | 4,050 | 15% |
| **Total** | **27,000** | **100%** |

Used an initial batch size of 32 images.

Configured training data with shuffling enabled, while validation and test data used deterministic ordering.

The initial DataLoader configuration was:

```python
BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)
```

The validation and test DataLoaders used the same batch size but disabled shuffling.

### Why Training Data Is Shuffled

Shuffling changes the order in which training examples are presented between epochs.

This helps avoid repeatedly exposing the model to observations in the same fixed sequence.

For validation and testing, fixed ordering simplifies reproducibility and makes it easier to associate predictions with original dataset examples.

### Key Takeaway

Training and evaluation datasets can share the same DataLoader structure while using different sampling and preprocessing behavior.

---

## 4. Inspecting Image Batches

Retrieved batches of EuroSAT satellite images and inspected their tensor properties.

The initial batch size was 32.

Each image contains three RGB channels and measures 64 × 64 pixels.

Therefore, a complete training batch has the shape:

\[
\boxed{(32,3,64,64)}
\]

This follows the standard PyTorch image tensor convention:

\[
(N,C,H,W)
\]

Where:

- \(N\): Batch size.
- \(C\): Number of image channels.
- \(H\): Image height.
- \(W\): Image width.

The corresponding label tensor has the shape:

\[
\boxed{(32)}
\]

Each label represents one of EuroSAT's ten land-use categories.

Also examined image and label data types.

The expected image representation uses `torch.float32`, while classification labels use integer indices represented by `torch.int64`.

### Batch Verification

Used assertions to verify:

- Image batches contain four dimensions.
- Images contain three channels.
- Image dimensions are 64 × 64.
- Labels have the correct shape.
- Image and label batch sizes match.
- Pixel values are finite.
- Class labels fall within the valid range from 0 to 9.

These checks provide a basic safeguard against malformed data entering the neural network.

---

## 5. Visualizing Normalized Training Batches

Reused the inverse-normalization concepts introduced in Exercise 3F.

The training dataset applies channel-wise standardization using RGB means and standard deviations calculated from training images during Exercise 3G.

To visualize these images correctly, the normalization must be reversed.

The inverse transformation is:

\[
x_c=z_c\sigma_c+\mu_c
\]

Where:

- \(z_c\): Standardized pixel intensity.
- \(\sigma_c\): Training-derived channel standard deviation.
- \(\mu_c\): Training-derived channel mean.

Implemented a reusable `denormalize_batch()` function that uses tensor broadcasting to reverse normalization across multiple images simultaneously.

Created a Matplotlib grid displaying 16 images from a training batch.

The visualization provided an opportunity to inspect the results of the complete preprocessing workflow.

The workflow included:

1. Retrieving images from EuroSAT.
2. Selecting observations from the training partition.
3. Applying training augmentation.
4. Converting images into tensors.
5. Applying channel-wise normalization.
6. Grouping images into batches.
7. Reversing normalization for visualization.

### Key Takeaway

Batch visualization is an important validation technique because it allows preprocessing problems to be identified before training a model.

---

## 6. Investigating Shuffling and Reproducibility

Explored how PyTorch random-number generators can control DataLoader sample ordering.

Used `torch.Generator()` with a fixed seed:

```python
generator = torch.Generator()
generator.manual_seed(42)
```

Constructed a reproducible DataLoader using the generator.

Conducted an experiment with a simple integer-index dataset to compare sample ordering under identical and different random seeds.

Verified that recreating generators with the same seed and repeating the same operations produced identical initial ordering.

Also reviewed why shuffling can produce different sample orders across successive epochs even when a fixed seed is used.

The random generator advances through a reproducible sequence rather than repeatedly returning the same ordering.

### Reproducibility Considerations

Randomness can originate from multiple sources, including:

- PyTorch sampling.
- Python's `random` module.
- NumPy random-number generators.
- Stochastic image augmentation.
- Multiprocessing workers.

Consequently, complete experiment reproducibility requires more than setting a single random seed.

### Key Takeaway

Reproducible sampling makes machine-learning experiments easier to compare, debug, and repeat.

---

## 7. Understanding DataLoader Worker Processes

Investigated the `num_workers` parameter and its effect on data-loading behavior.

Reviewed configurations involving zero, two, and four worker processes.

With `num_workers=0`, image retrieval and preprocessing occur in the main Python process.

With multiple workers, data loading can occur in parallel subprocesses.

Potential advantages include:

- Overlapping image loading with other work.
- Parallel image decoding.
- Parallel preprocessing transformations.
- Increased data-loading throughput.

However, additional workers also introduce process-management overhead and consume memory and CPU resources.

### DGX Spark Considerations

The NVIDIA DGX Spark uses an integrated Grace Blackwell architecture with unified CPU/GPU memory.

Because of this architecture, performance characteristics may differ from systems using discrete GPUs.

For EuroSAT's relatively small 64 × 64 images, multiprocessing overhead may sometimes outweigh the benefits of additional workers.

The exercise therefore emphasized benchmarking actual performance rather than assuming that more workers are always better.

---

## 8. Benchmarking DataLoader Throughput

Developed a reusable benchmarking function to measure how quickly DataLoaders produce batches of images.

Used `time.perf_counter()` to measure elapsed time.

Calculated throughput as:

\[
\boxed{
\text{Throughput}=
\frac{\text{Images Processed}}
{\text{Elapsed Time}}
}
\]

Expressed throughput in images per second.

The benchmark function recorded:

- Number of batches.
- Number of images.
- Total elapsed time.
- Images processed per second.

Compared configurations using different worker counts.

Organized the measurements in a pandas DataFrame and generated a bar chart comparing throughput.

This extended the benchmarking techniques introduced in Notebook 02, where CPU and GPU convolution performance were evaluated.

### Benchmark Interpretation

DataLoader throughput measures how quickly batches are produced by the data-loading pipeline.

It does not directly measure CNN training speed or GPU computational throughput.

The best worker configuration depends on the environment, storage performance, preprocessing operations, and multiprocessing overhead.

No specific throughput values are recorded in this learning log because the numerical benchmark results are retained in the notebook.

### Key Takeaway

Performance optimization should be guided by repeatable measurements rather than assumptions about hardware capabilities.

---

## 9. Investigating Pinned Memory

Explored the `pin_memory` parameter in PyTorch DataLoaders.

Pinned memory refers to page-locked host memory that can support efficient transfers to CUDA devices.

On systems using discrete GPUs, pinned memory can improve transfer performance in some workloads.

However, the DGX Spark's unified-memory architecture makes it important to evaluate the benefits experimentally.

Compared DataLoader configurations with pinned memory enabled and disabled.

Reviewed the distinction between:

- CPU-side DataLoader throughput.
- Host-to-device transfer behavior.
- Overall training throughput.

A faster DataLoader benchmark does not necessarily imply a proportional improvement in end-to-end CNN training speed.

### Key Takeaway

Pinned memory is a performance optimization that should be evaluated in the context of the actual hardware and workload.

---

## 10. Preparing Image Batches for GPU Computation

Verified PyTorch CUDA availability on the NVIDIA DGX Spark.

Selected the compute device using:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

Transferred image and label batches to the selected device using:

```python
images = images.to(
    device,
    non_blocking=True
)

labels = labels.to(
    device,
    non_blocking=True
)
```

Inspected tensor device assignments and verified compatibility with CUDA computation.

Also reviewed the role of `non_blocking=True` when transferring tensors.

The parameter can permit asynchronous transfers under appropriate conditions, but does not guarantee improved performance in every environment.

### Key Takeaway

DataLoaders normally produce CPU tensors, while the training loop is responsible for moving batches to the device used by the model.

---

## 11. Verifying Compatibility With Convolutional Layers

Connected the DataLoader workflow to the convolution operations studied in Notebook 02.

Created a simple PyTorch convolutional layer:

```python
conv = torch.nn.Conv2d(
    in_channels=3,
    out_channels=16,
    kernel_size=3,
    padding=1
).to(device)
```

Passed a batch of EuroSAT satellite images through the layer.

For a batch size of 32, the expected input shape was:

\[
(32,3,64,64)
\]

The convolutional layer produced:

\[
\boxed{(32,16,64,64)}
\]

This demonstrated how convolution transforms the channel dimension while preserving spatial dimensions when configured with appropriate padding.

The output contained 16 feature maps for each image.

### Key Takeaway

The preprocessing and DataLoader pipeline produces tensors compatible with the convolutional layers that will form the foundation of the custom CNN.

---

## 12. Creating a Reusable DataLoader Factory

Implemented a `build_dataloaders()` function for constructing training, validation, and test DataLoaders from existing dataset objects.

The function accepts configurable parameters including:

- Batch size.
- Number of worker processes.
- Pinned memory setting.
- Random seed.

It also supports persistent workers when multiprocessing is enabled.

The factory separates DataLoader configuration from the underlying dataset definitions.

This makes it easier to compare configurations and reuse the same dataset preparation workflow across multiple CNN architectures.

### Key Takeaway

Reusable data-loading utilities improve code organization, reduce duplication, and make experiments easier to reproduce.

---

## 13. Final Batch Verification

Investigated how DataLoaders handle datasets whose sizes are not evenly divisible by the batch size.

Using a batch size of 32, the expected number of batches is:

| Dataset | Images | Batches |
|---|---:|---:|
| Training | 18,900 | 591 |
| Validation | 4,050 | 127 |
| Test | 4,050 | 127 |

The calculation uses:

\[
\text{Batches}=
\left\lceil
\frac{\text{Dataset Size}}{\text{Batch Size}}
\right\rceil
\]

For validation:

\[
\left\lceil\frac{4050}{32}\right\rceil=127
\]

The final validation batch contains two images when `drop_last=False`.

This behavior ensures that every validation example contributes to the evaluation.

### Key Takeaway

The final batch may contain fewer examples than the configured batch size. Evaluation pipelines should generally retain these observations rather than discard them.

---

## 14. Skills Practiced

### PyTorch Data Management

- Creating DataLoaders.
- Configuring batch sizes.
- Shuffling training datasets.
- Maintaining deterministic evaluation ordering.
- Inspecting image and label batches.
- Understanding partial batches.
- Configuring worker processes.
- Understanding persistent workers.
- Using pinned memory.

### Tensor Operations

- Working with four-dimensional image batches.
- Understanding NCHW tensor organization.
- Tensor broadcasting.
- Reversing image normalization.
- Inspecting tensor dimensions and data types.
- Transferring tensors to CUDA.
- Verifying tensor properties.

### Performance Analysis

- Benchmarking data-loading throughput.
- Measuring elapsed time using `time.perf_counter()`.
- Comparing worker configurations.
- Investigating pinned memory.
- Interpreting images-per-second measurements.
- Distinguishing data-loading performance from training performance.

### Reproducibility

- Using fixed random seeds.
- Creating PyTorch random generators.
- Controlling sample ordering.
- Understanding stochastic augmentation.
- Considering multiprocessing reproducibility.
- Developing reusable configuration functions.

### Visualization and Validation

- Visualizing image batches with Matplotlib.
- Verifying class labels.
- Inspecting augmented images.
- Creating automated assertions.
- Testing convolutional layer compatibility.

---

## 15. Connection to Previous Work

### Project 00 — CPU/GPU Benchmarking

The DataLoader performance experiments reinforced earlier work measuring computational throughput and comparing different execution configurations.

The same principle applies: hardware and software performance should be measured empirically.

### Project 01 — Deep Learning for Tabular Data

Project 01 introduced the broader deep-learning workflow involving training, validation, batching, optimization, and GPU computation.

Exercise 3H applied similar principles to multidimensional image data.

### Project 02 — Notebook 02

Notebook 02 investigated convolutional operations, feature maps, and CPU/GPU performance.

Today's exercise connected those convolutional concepts to the infrastructure needed to deliver actual satellite images to a CNN.

### Project 02 — Exercises 3F and 3G

Exercise 3F developed image normalization and augmentation transformations.

Exercise 3G established reproducible dataset partitions and training-derived normalization statistics.

Exercise 3H combined those components into a functional data-loading pipeline.

---

## 16. Relevance to CNN Development

The DataLoader infrastructure developed during this exercise will support the next phase of Project 02.

The training pipeline can provide randomized, augmented image batches for gradient-based optimization.

Validation and test DataLoaders will provide deterministic image batches for model evaluation.

The GPU transfer workflow will allow the CNN to perform computations using the NVIDIA DGX Spark.

These components will be reused when investigating:

- Custom CNN architectures.
- Different batch sizes.
- Optimizers and learning rates.
- Training and validation losses.
- Early stopping.
- Regularization.
- GPU performance.
- Transfer learning.
- Model evaluation and error analysis.

The completion of Exercise 3H means the essential data-loading infrastructure has been developed.

---

## 17. Next Steps

### Exercise 3I — Final Dataset Review

The final exercise in Notebook 03 will consolidate and validate the complete dataset preparation workflow.

Planned tasks include:

1. Auditing dataset integrity.
2. Verifying class labels and image dimensions.
3. Reviewing train/validation/test partitions.
4. Confirming normalization parameters.
5. Validating preprocessing transformations.
6. Inspecting final DataLoader configurations.
7. Documenting reproducibility settings.
8. Reviewing dataset limitations.
9. Preparing a final dataset configuration report.
10. Confirming readiness for CNN training.

### Upcoming Phase — Custom CNN Development

After completing Notebook 03, the project will proceed to designing and training a custom convolutional neural network.

The initial objective will be to establish a reliable baseline model before introducing more advanced architectures.

---

## Session Summary

Completed Exercise 3H of Notebook 03, developing and investigating PyTorch DataLoaders for EuroSAT satellite image classification.

Constructed training, validation, and test data-loading pipelines, inspected image batches, visualized normalized satellite imagery, and investigated reproducible shuffling.

Explored multiprocessing, pinned memory, and data-loading performance on the NVIDIA DGX Spark.

Verified GPU batch transfers and compatibility with PyTorch convolutional layers.

Developed a reusable DataLoader factory to support future CNN experiments.

This session connected the dataset preparation workflow to the computational requirements of neural network training.

**Current milestone:** Notebook 03 — Exercises 3A through 3H completed.

**Next milestone:** Exercise 3I — Final Dataset Review and Documentation.

# Learning Log — December 26, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `03_eurosat_dataset_exploration.ipynb`  
**Phase:** 2 — Dataset Exploration and Preparation  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, torchvision, NumPy, pandas, scikit-learn  
**Status:** Exercise 3I Completed — Notebook 03 Complete (9 of 9 Exercises)

---

## 1. Today's Objectives

Continued working on Project 02 of my data science and machine-learning portfolio development plan.

Completed **Exercise 3I — Final Dataset Audit, Reproducibility, and CNN Readiness**, the final exercise of Notebook 03.

The primary objective was to consolidate and verify the dataset preparation workflow developed throughout Exercises 3A–3H.

This involved auditing the EuroSAT dataset, verifying the training/validation/test partitions, reviewing training-derived normalization parameters, validating PyTorch DataLoaders, testing compatibility with GPU-based convolutional operations, and preserving important reproducibility artifacts.

The completion of this exercise marks the end of the dataset exploration and preparation stage and establishes the foundation for CNN development.

## 2. Final EuroSAT Dataset Integrity Audit

Reviewed the structure and characteristics of the EuroSAT RGB dataset.

The dataset contains:

| Property | Value |
|---|---|
| Dataset | EuroSAT RGB |
| Source | Sentinel-2 satellite imagery |
| Total images | 27,000 |
| Classes | 10 |
| Image resolution | 64 × 64 |
| Channels | 3 (RGB) |
| Task | Multiclass land-use classification |

Used programmatic assertions to verify dataset size, class counts, label structure, and image properties.

Inspected representative examples from each class to confirm that images were compatible with the expected RGB representation.

This reinforced the importance of validating data structure before beginning computationally expensive training experiments.

**Key takeaway:** Data integrity checks make machine-learning workflows more reliable and help detect incorrect assumptions before they affect model training.

## 3. Verifying Dataset Partitions

Revisited the stratified training, validation, and test partitions created in Exercise 3G.

| Partition | Percentage | Images |
|---|---:|---:|
| Training | 70% | 18,900 |
| Validation | 15% | 4,050 |
| Test | 15% | 4,050 |
| **Total** | **100%** | **27,000** |

Verified that the partitions satisfied three important requirements.

**Uniqueness:** Each partition contains unique dataset indices.

**Disjointness:** No dataset index is shared between training, validation, and testing.

**Completeness:** The union of all three partitions covers the original dataset.

Used Python sets and assertions to verify these properties.

The partitioning workflow maintains a clear separation between data used for model training, validation-based development, and final evaluation.

### Mathematical Interpretation

The disjointness requirements are:

\[
Train \cap Validation = \varnothing
\]

\[
Train \cap Test = \varnothing
\]

\[
Validation \cap Test = \varnothing
\]

The completeness requirement is:

\[
Train \cup Validation \cup Test = Dataset
\]

These conditions form an important foundation for preventing direct sample leakage.

## 4. Auditing Stratified Class Distributions

Compared land-use class proportions across the original dataset and the three partitions.

Used NumPy and pandas to calculate class percentages and measure deviations from the original distribution.

The analysis confirmed the purpose of stratification: maintaining approximately consistent class representation across training, validation, and testing.

This is especially important because EuroSAT is not perfectly balanced.

Some categories contain 3,000 images, while others contain 2,500 or 2,000.

Consistent class proportions help establish fairer conditions for evaluating classification performance.

**Key takeaway:** Stratification reduces unnecessary differences in class composition but does not guarantee geographic independence or eliminate every source of dataset bias.

## 5. Verifying Training-Derived RGB Normalization

Revisited the normalization parameters calculated during Exercise 3G.

The preprocessing workflow standardizes each channel using:

\[
z_c=\frac{x_c-\mu_c}{\sigma_c}
\]

Where \(\mu_c\) and \(\sigma_c\) are the mean and standard deviation calculated from training images.

Performed numerical checks to ensure that:

- Three RGB means and standard deviations were present.
- All values were finite.
- Standard deviations were positive.
- Channel means were within the expected range for scaled RGB values.

Also revisited the procedure for independently calculating training-set RGB statistics.

The training partition contains 18,900 images, each containing 4,096 pixel positions.

This represents:

\[
18,900 \times 4,096
=
\boxed{77,414,400}
\]

pixel positions per channel.

The independent statistical verification provides an opportunity to confirm that saved normalization parameters match the training partition.

### Importance of Training-Only Normalization

This exercise reinforced why validation and test images must not influence fitted normalization parameters.

Using held-out data to calculate normalization statistics would introduce information from the evaluation partitions into the preprocessing procedure.

The correct workflow is to calculate normalization statistics from training images and apply those same values consistently to all three partitions.

## 6. Validating PyTorch DataLoaders

Reviewed the DataLoaders developed during Exercise 3H.

Verified that training, validation, and test DataLoaders produced batches containing appropriately shaped image and label tensors.

The standard PyTorch image-batch representation is:

\[
\boxed{(N,C,H,W)}
\]

For a batch size of 32, this becomes:

\[
(32,3,64,64)
\]

The corresponding labels are represented as a one-dimensional tensor containing class indices.

The batch audit examined:

- Tensor dimensions.
- Image and label batch sizes.
- Data types.
- Finite pixel values.
- Valid class indices.
- Compatibility with the expected CNN input structure.

Also reviewed the deterministic behavior of validation and test preprocessing.

### Key Takeaway

A validated DataLoader pipeline provides confidence that the neural network will receive appropriately structured input data during training and evaluation.

## 7. GPU Convolution Smoke Test

Connected the completed data pipeline to the convolutional concepts introduced in Notebook 02.

Retrieved a batch from the training DataLoader, transferred it to the selected PyTorch device, and passed it through a simple convolutional layer.

The convolutional layer was configured with:

- Three input channels.
- Sixteen output channels.
- A 3 × 3 kernel.
- Padding of one pixel.

For a batch size of 32, the expected transformation was:

\[
(32,3,64,64)
\longrightarrow
(32,16,64,64)
\]

This demonstrated how an RGB image batch can be transformed into multiple feature maps while retaining its spatial dimensions.

The smoke test connected dataset loading, preprocessing, batching, device management, and convolution into a single computational workflow.

**Key takeaway:** The data preparation pipeline is compatible with the tensor format expected by PyTorch convolutional layers.

## 8. Preserving Reproducibility Artifacts

An important part of today's work involved ensuring that the dataset configuration files were properly saved.

Initially encountered an issue in which the files created during Exercise 3G were missing.

Investigated the output-saving logic and identified that the `SAVE_OUTPUTS` configuration could prevent essential files from being written.

Modified the saving procedure so that important reproducibility artifacts are saved explicitly rather than depending on an optional exploratory-output flag.

The primary files are:

```text
results/
└── metrics/
    ├── eurosat_split_manifest.csv
    ├── eurosat_normalization.json
    └── eurosat_final_dataset_config.json
```

### Split Manifest

`eurosat_split_manifest.csv` records the assignment of dataset examples to training, validation, and test partitions.

### Normalization Configuration

`eurosat_normalization.json` preserves the training-derived RGB normalization parameters and related information.

### Final Dataset Configuration

`eurosat_final_dataset_config.json` records the overall dataset preparation configuration, including dataset properties, partition sizes, normalization parameters, DataLoader settings, and software information.

These files support reproducibility and reduce the need to reconstruct experimental configurations manually.

### Additional Programming Lesson

Encountered a Python `NameError` when the notebook attempted to evaluate an undefined `SAVE_OUTPUTS` variable.

Resolved the issue by separating essential configuration-file saving from optional exploratory-output saving.

This reinforced the importance of understanding variable scope, notebook execution state, and dependencies between Jupyter cells.

**Key takeaway:** Essential reproducibility artifacts should be deliberately preserved and verified rather than relying on temporary notebook state.

## 9. Documenting Methodological Limitations

Reviewed the limitations of the dataset and initial evaluation methodology.

### RGB-Only Imagery

The project currently uses RGB satellite imagery rather than all available Sentinel-2 spectral bands.

Additional spectral information may provide useful features for distinguishing land-cover categories.

### Spatial Resolution

The 64 × 64 image patches may limit the spatial detail available for recognizing small structures.

### Geographic Generalization

The random stratified split prevents the same indexed image from appearing in multiple partitions but does not guarantee that the partitions are geographically independent.

Images originating from nearby regions may share environmental or spatial characteristics.

Consequently, classification performance on a random split should not automatically be interpreted as performance on geographically unfamiliar imagery.

### Augmentation Assumptions

Geometric transformations and color adjustments are reasonable initial augmentation candidates, but their effectiveness must be evaluated experimentally.

### Class Imbalance

Although EuroSAT's class imbalance is relatively modest, overall accuracy may not fully describe performance across all ten categories.

Future evaluations should include per-class precision, recall, F1 scores, and confusion matrices.

## 10. Final Notebook Documentation

Prepared the final dataset summary describing the entire Notebook 03 workflow.

The completed notebook now covers:

- Dataset preparation and loading.
- Class distribution analysis.
- Visual exploration.
- Pixel-intensity statistics.
- Channel-wise normalization.
- Image augmentation.
- Stratified dataset splitting.
- Training-derived preprocessing.
- PyTorch DataLoaders.
- GPU tensor preparation.
- Reproducibility configuration.
- Final dataset validation.

The documentation establishes a clear transition from exploratory analysis to CNN development.

## 11. Skills Practiced

**Python and Software Development**
- Writing reusable validation functions.
- Creating automated assertions.
- Debugging undefined variables.
- Managing Jupyter notebook state.
- Working with file paths.
- Serializing configuration files with JSON.
- Exporting dataset manifests with pandas.

**Statistical Analysis**
- Verifying class proportions.
- Calculating distribution differences.
- Reviewing means and standard deviations.
- Validating normalization parameters.
- Comparing independent statistical calculations.

**PyTorch**
- Validating custom Dataset objects.
- Inspecting DataLoader outputs.
- Working with four-dimensional image tensors.
- Transferring tensors to CUDA.
- Testing convolutional layers.
- Verifying deterministic preprocessing.

**Machine-Learning Methodology**
- Dataset integrity auditing.
- Reproducible partitioning.
- Data leakage prevention.
- Training-only preprocessing.
- Experiment configuration management.
- Identifying evaluation limitations.
- Preparing technical documentation.

## 12. Connection to Previous Work

### Project 01 — Deep Learning for Tabular Data

Reinforced the importance of maintaining separate training, validation, and test datasets.

The principles of preprocessing, preventing data leakage, and evaluating generalization apply across machine-learning domains.

### Project 02 — Notebook 01

Notebook 01 established the fundamentals of image representations and tensor operations.

### Project 02 — Notebook 02

Notebook 02 developed an understanding of convolutional operations, feature maps, multichannel processing, and GPU computation.

### Project 02 — Notebook 03

Notebook 03 brought these concepts into a complete satellite image preparation workflow.

The work now provides the foundation for training convolutional neural networks using real-world imagery.

## 13. Key Takeaways

Reliable machine-learning development requires more than selecting a model architecture.

Data integrity, reproducibility, correct preprocessing, and evaluation methodology are essential components of a trustworthy experiment.

Automated verification can detect configuration problems before they affect model training.

Training-derived normalization parameters help prevent evaluation data leakage.

Stratified splitting preserves class proportions but does not guarantee geographic independence.

DataLoaders connect preprocessing pipelines to efficient batched model computation.

Reproducibility artifacts should be saved and verified independently of optional exploratory figures.

Maintaining clean configuration files and reusable code will simplify comparisons between CNN architectures.

## 14. Project Milestone — Notebook 03 Completed

Completed all nine exercises of Notebook 03:

| Exercise | Topic | Status |
|---|---|---|
| 3A | Dataset and Environment Preparation | Complete |
| 3B | Downloading and Loading EuroSAT | Complete |
| 3C | Class Distribution Analysis | Complete |
| 3D | Satellite Image Visualization | Complete |
| 3E | Pixel and Channel Statistics | Complete |
| 3F | Normalization and Preprocessing | Complete |
| 3G | Train/Validation/Test Splitting | Complete |
| 3H | PyTorch DataLoaders | Complete |
| 3I | Final Dataset Audit and Documentation | Complete |

**Notebook 03 completion: 100%.**

The project has progressed from analyzing satellite images to preparing an end-to-end image data pipeline suitable for CNN training.

## 15. Next Steps — Notebook 04

The next phase will focus on constructing and training a custom convolutional neural network.

Planned topics include:

1. Reviewing CNN architecture components.
2. Designing convolutional feature extraction blocks.
3. Understanding pooling and spatial dimension reduction.
4. Constructing a classification head.
5. Implementing the complete CNN in PyTorch.
6. Inspecting layer dimensions and trainable parameters.
7. Selecting loss functions and optimizers.
8. Developing a training and validation loop.
9. Training the CNN on the NVIDIA DGX Spark.
10. Evaluating initial classification performance.

The first objective will be to establish a working custom CNN baseline before progressing to more advanced architectures or transfer learning.

## Session Summary

Completed Exercise 3I and finished Notebook 03 of Project 02.

Performed a final review of EuroSAT dataset integrity, class distributions, dataset partitions, training-derived normalization, preprocessing pipelines, DataLoaders, and GPU compatibility.

Resolved file-saving and notebook configuration issues to preserve the reproducibility artifacts required for future experiments.

Documented methodological limitations and prepared the final dataset summary.

This session marks the completion of the dataset exploration and preparation phase and establishes the foundation for developing a full convolutional neural network on the NVIDIA DGX Spark.

**Current milestone:** Notebook 03 completed — 9 of 9 exercises.

**Next milestone:** Notebook 04 — Building and Training the First Custom CNN.

# Learning Log — December 27, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `04_first_cnn_architecture.ipynb`  
**Phase:** 3 — CNN Development and Training  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, torchvision, NumPy  
**Status:** Exercises 4A and 4B Completed — Notebook 04 In Progress

---

## 1. Today's Objectives

Began Notebook 04 of Project 02, transitioning from dataset exploration and preparation into convolutional neural network development.

Completed two exercises:

- **Exercise 4A — CNN Architecture Overview**
- **Exercise 4B — Implementing the First CNN**

The primary objectives were to understand how individual convolutional operations are combined into a complete neural network, implement a custom CNN using PyTorch, investigate how tensor dimensions change through the network, and verify compatibility with the NVIDIA DGX Spark's GPU.

This work builds directly on the convolutional mathematics studied in Notebook 02 and the reproducible EuroSAT data pipeline developed in Notebook 03.

The focus was on constructing and understanding the model architecture rather than training it.

---

## 2. Exercise 4A — CNN Architecture Overview

### Reviewing the Complete CNN Pipeline

Investigated how convolutional layers, activation functions, pooling operations, and classification layers are organized into a complete neural network.

The proposed architecture processes 64 × 64 RGB satellite images and produces ten output scores corresponding to the EuroSAT land-use categories.

The network consists of three convolutional feature extraction blocks followed by a classification head.

Each convolutional block combines:

1. A two-dimensional convolution.
2. A ReLU activation.
3. A max-pooling operation.

The convolutional layers progressively increase the number of learned feature channels while the pooling operations reduce spatial resolution.

### Understanding Feature Extraction

Reviewed how successive convolutional layers can learn increasingly complex representations.

Early layers can respond to relatively simple local patterns, including edges, color transitions, and textures.

Deeper layers combine information from earlier feature maps, potentially learning more complex relationships involving vegetation patterns, agricultural fields, roads, buildings, and other spatial structures.

This reinforced the idea that convolutional networks learn hierarchical feature representations rather than relying exclusively on predefined image statistics.

### Tensor Dimension Analysis

Traced the expected dimensions of an image batch as it passes through the network.

Using a batch size of 32:

| Stage | Tensor Shape |
|---|---|
| Input images | (32, 3, 64, 64) |
| Convolutional Block 1 | (32, 32, 32, 32) |
| Convolutional Block 2 | (32, 64, 16, 16) |
| Convolutional Block 3 | (32, 128, 8, 8) |
| Global Average Pooling | (32, 128, 1, 1) |
| Flattened features | (32, 128) |
| Classification output | (32, 10) |

The architecture demonstrates two important relationships.

**Spatial dimensions decrease:** Pooling reduces image height and width from 64 × 64 to 8 × 8 across the three blocks.

**Feature channels increase:** The number of channels grows from 3 input channels to 32, 64, and finally 128 learned feature maps.

This allows the network to represent increasingly rich feature combinations while controlling the spatial size of intermediate activations.

### Applying the Convolution Output Formula

Reviewed how convolutional output dimensions depend on input size, kernel size, padding, stride, and dilation.

For a convolutional operation with dilation \(D\):

\[
H_{out}=
\left\lfloor
\frac{H_{in}+2P-D(K-1)-1}{S}+1
\right\rfloor
\]

Where:

- \(H_{in}\): Input height.
- \(P\): Padding.
- \(D\): Dilation.
- \(K\): Kernel size.
- \(S\): Stride.

Using a 3 × 3 kernel, stride 1, dilation 1, and padding 1 preserves the input's spatial dimensions.

A subsequent 2 × 2 max-pooling operation with stride 2 reduces the height and width by half.

This connected the architecture to the convolutional mathematics developed in Notebook 02.

---

## 3. Exercise 4B — Implementing the First CNN

### Building a Custom PyTorch Model

Implemented the initial CNN using PyTorch's `torch.nn.Module` framework.

The architecture includes:

- Three convolutional layers.
- ReLU activation functions.
- Max-pooling operations.
- Global average pooling.
- A linear classification layer.

The model accepts three-channel RGB images and returns ten classification scores.

### Understanding `nn.Module`

Investigated the structure of a custom PyTorch neural network.

The `__init__()` method defines the model's layers and trainable components.

The `forward()` method describes how input tensors move through those layers.

This separation allows PyTorch to register model parameters and construct the computational graph required for automatic differentiation.

The exercise reinforced object-oriented Python programming in the context of deep learning.

### Convolutional Block Design

The first convolutional layer maps three RGB channels into 32 feature channels.

The second maps 32 channels into 64.

The third maps 64 channels into 128.

Each block includes a nonlinear ReLU activation and spatial downsampling through max pooling.

ReLU applies:

\[
f(x)=\max(0,x)
\]

This introduces nonlinearity, allowing the network to represent relationships that could not be learned through a sequence of linear operations alone.

Max pooling reduces spatial dimensions by retaining the largest activation within each pooling region.

### Global Average Pooling

Investigated the role of global average pooling in reducing feature maps to a compact representation.

Following the third convolutional block, the network contains 128 feature maps with spatial dimensions of 8 × 8.

Global average pooling reduces each feature map to one value by averaging across its spatial positions.

The resulting representation contains 128 features per image.

This avoids constructing a large fully connected layer using all 8 × 8 spatial positions.

Global average pooling reduces the number of parameters required by the classification head and helps make the architecture compact.

### Classification Head

The final linear layer maps 128 features into ten class scores:

\[
\mathbb{R}^{128}\rightarrow\mathbb{R}^{10}
\]

These outputs are called **logits**.

Logits are raw model scores rather than normalized probabilities.

They can be converted into probabilities using softmax, although PyTorch's `CrossEntropyLoss` accepts raw logits directly.

The network will not produce meaningful land-use predictions until its parameters have been trained.

---

## 4. Investigating Trainable Parameters

Reviewed how the number of trainable parameters depends on the dimensions of convolutional kernels and classification layers.

For a convolutional layer with a bias term:

\[
\text{Parameters}
=
C_{out}(C_{in}K_hK_w+1)
\]

Where:

- \(C_{in}\): Input channels.
- \(C_{out}\): Output channels.
- \(K_h,K_w\): Kernel dimensions.

For the planned architecture:

| Layer | Parameters |
|---|---:|
| Conv2d: 3 → 32 | 896 |
| Conv2d: 32 → 64 | 18,496 |
| Conv2d: 64 → 128 | 73,856 |
| Linear: 128 → 10 | 1,290 |
| **Total** | **94,538** |

The model therefore contains:

\[
\boxed{94,538\text{ trainable parameters}}
\]

This is a relatively small CNN, intentionally designed to make its architecture understandable and provide an initial experimental baseline.

The parameter analysis also demonstrated that deeper convolutional layers can account for a substantial portion of a network's trainable weights.

The architecture's modest size makes it suitable for early experiments before investigating more advanced models.

---

## 5. Verifying the Forward Pass

Tested the CNN's ability to process image batches.

The forward pass takes an input tensor and applies the model's layers in sequence.

For a batch of 32 RGB satellite images:

\[
X\in\mathbb{R}^{32\times3\times64\times64}
\]

The expected output is:

\[
\boxed{Y\in\mathbb{R}^{32\times10}}
\]

Each row contains ten scores corresponding to the possible EuroSAT classes.

This verified the relationship between the model's input dimensions, intermediate representations, and classification outputs.

The exercise also reinforced the importance of testing tensor shapes before implementing the training loop.

Shape mismatches are common errors when developing neural networks, particularly when transitioning between convolutional and fully connected layers.

---

## 6. GPU Compatibility and Model Execution

Continued applying PyTorch CUDA concepts on the NVIDIA DGX Spark.

The exercise involved preparing the model and input tensors for computation on the selected device.

Reviewed how model parameters and input tensors must reside on compatible devices.

A typical workflow uses:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
images = images.to(device)
```

The CNN architecture was designed to process the normalized satellite image batches produced by Notebook 03.

This connected the data preparation pipeline to the model implementation.

The GPU forward-pass experiment serves as an initial computational verification rather than a measurement of predictive performance.

---

## 7. Connection to Linear Algebra

The concepts explored today reinforced the relationship between neural networks and linear algebra.

Convolutional layers perform structured linear operations involving learned weights and input activations.

Feature maps can be represented as multidimensional tensors.

Linear classification layers perform matrix multiplication and bias addition.

For a batch of feature vectors:

\[
X\in\mathbb{R}^{N\times128}
\]

The classification layer computes:

\[
Y=XW^T+b
\]

Where:

\[
W\in\mathbb{R}^{10\times128}
\]

and:

\[
Y\in\mathbb{R}^{N\times10}
\]

This provided a practical application of matrix dimensions and linear transformations.

It also reinforced how mathematical concepts from linear algebra form the foundation of modern neural network architectures.

---

## 8. Skills Practiced

**Deep-Learning Architecture**
- Designing convolutional neural networks.
- Organizing sequential feature extraction blocks.
- Understanding hierarchical representations.
- Applying nonlinear activation functions.
- Using max pooling.
- Using global average pooling.
- Designing multiclass classification heads.

**PyTorch Programming**
- Implementing `nn.Module`.
- Defining model layers using `__init__()`.
- Implementing the `forward()` method.
- Working with `nn.Conv2d`.
- Using ReLU and pooling operations.
- Creating linear output layers.
- Inspecting model parameters.
- Running forward passes.

**Mathematics**
- Calculating convolutional output dimensions.
- Tracking tensor shapes.
- Calculating trainable parameters.
- Understanding matrix dimensions.
- Relating neural networks to linear transformations.
- Understanding logits and classification outputs.

**GPU Computing**
- Selecting CUDA devices.
- Moving models and tensors to the GPU.
- Verifying device compatibility.
- Testing inference operations.

**Software Engineering**
- Building reusable model components.
- Organizing code into a custom model class.
- Verifying model architecture assumptions.
- Testing intermediate tensor dimensions.
- Developing a reproducible model implementation.

---

## 9. Key Takeaways

A convolutional neural network combines multiple feature extraction operations into a trainable model.

Convolutional layers learn spatial filters that respond to patterns in image data.

Successive layers can combine simple features into increasingly complex representations.

Increasing the number of channels allows the network to learn additional feature representations.

Pooling reduces spatial dimensions and computational requirements.

Nonlinear activation functions allow the network to represent complex relationships.

Global average pooling creates a compact representation of the learned feature maps.

The classification head converts the learned features into class logits.

Understanding tensor dimensions is essential when designing and debugging neural networks.

Parameter counts help characterize model complexity and guide architectural decisions.

A successful forward pass verifies that a model can process input tensors, but does not establish predictive accuracy.

---

## 10. Connection to Previous Work

### Notebook 01 — Computer Vision Fundamentals

Introduced image representation, RGB channels, NumPy arrays, and PyTorch tensors.

### Notebook 02 — Convolutions and Feature Maps

Developed the mathematical and computational foundations of convolution, including multichannel operations, feature extraction, activation functions, and GPU execution.

### Notebook 03 — EuroSAT Dataset Exploration

Established a reproducible training, validation, and test pipeline with image normalization, augmentation, and PyTorch DataLoaders.

### Notebook 04 — CNN Architecture

Today's exercises brought these concepts together into a complete neural network architecture capable of accepting prepared satellite image batches and producing classification outputs.

The work marks the beginning of the model-development stage of Project 02.

---

## 11. Relevance to Future Model Development

The initial CNN architecture will serve as a foundation for future training and evaluation experiments.

Once trained, it will provide a baseline against which additional models can be compared.

Potential future improvements include:

- Deeper convolutional architectures.
- Batch normalization.
- Dropout.
- Alternative pooling strategies.
- Learning-rate scheduling.
- Weight decay and other regularization techniques.
- Transfer learning.
- Pretrained ResNet and EfficientNet architectures.

However, the immediate priority is to understand and successfully train the initial custom CNN before introducing additional complexity.

---

## 12. Next Steps

Continue Notebook 04 with the remaining architecture and training exercises.

The immediate focus will be:

1. Investigating feature maps and pooling behavior.
2. Reviewing the classification head and logits.
3. Verifying the complete architecture and parameter counts.
4. Selecting a loss function and optimizer.
5. Implementing the training and validation loops.
6. Training the CNN using the DGX Spark GPU.
7. Evaluating classification performance.

The goal is to establish a working, evaluated custom CNN before comparing more advanced architectures.

---

## Session Summary

Completed Exercises 4A and 4B of Notebook 04, beginning the CNN development phase of Project 02.

Reviewed the structure of convolutional neural networks and implemented an initial custom architecture using PyTorch.

Investigated convolutional feature extraction, nonlinear activation functions, pooling, global average pooling, parameter counts, and classification outputs.

Traced tensor dimensions through the network and explored GPU-compatible forward execution.

Reinforced the relationship between convolutional neural networks, tensor operations, and linear algebra.

This session marks the transition from dataset preparation to constructing the trainable model itself.

**Current milestone:** Notebook 04 — Exercises 4A and 4B complete.

**Next milestone:** Exercise 4C — Feature Maps, Pooling, and Model Capacity.

# Learning Log — December 29, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `04_first_cnn_architecture.ipynb`  
**Phase:** 3 — CNN Development and Training  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, NumPy, pandas, Matplotlib  
**Status:** Exercise 4C Completed — 3 of 10 Notebook Exercises Complete

---

## 1. Today's Objectives

Continued working on Project 02 of my data science and machine-learning portfolio development plan.

Completed **Exercise 4C — Feature Maps, Pooling, and Network Capacity**, focusing on understanding the internal operations of the custom convolutional neural network developed in Exercises 4A and 4B.

The primary objective was to investigate how convolutional feature maps are generated and transformed, how ReLU affects activation values, how max pooling reduces spatial resolution, and how receptive fields and parameter counts relate to network architecture.

This exercise built upon the mathematical foundations established in Notebook 02 and the CNN implementation completed earlier in Notebook 04.

The work emphasized examining the internal behavior of the network rather than treating it as a black box.

Because the model has not yet been trained, the experiments investigated architectural behavior using randomly initialized convolutional filters.

---

## 2. Extracting Intermediate CNN Activations

Investigated the intermediate feature representations produced by the three convolutional blocks.

Used the model's `features` sequence to inspect activations after convolution, ReLU, and max pooling.

Applied `torch.no_grad()` during the forward pass to avoid unnecessary gradient tracking.

Stored intermediate activations for analysis and visualization.

Reviewed the distinction between individual image tensors and the multidimensional feature maps generated by convolutional layers.

### Feature-Map Dimensions

| Layer | Operation | Output Shape |
|---|---|---|
| Input | RGB image batch | (1, 3, 64, 64) |
| Conv1 | 3 → 32 channels | (1, 32, 64, 64) |
| ReLU1 | Nonlinear activation | (1, 32, 64, 64) |
| Pool1 | Spatial downsampling | (1, 32, 32, 32) |
| Conv2 | 32 → 64 channels | (1, 64, 32, 32) |
| ReLU2 | Nonlinear activation | (1, 64, 32, 32) |
| Pool2 | Spatial downsampling | (1, 64, 16, 16) |
| Conv3 | 64 → 128 channels | (1, 128, 16, 16) |
| ReLU3 | Nonlinear activation | (1, 128, 16, 16) |
| Pool3 | Spatial downsampling | (1, 128, 8, 8) |

The architecture progressively increases the number of feature channels while decreasing spatial resolution.

### Key Takeaway

Feature maps represent the responses of convolutional filters to input data.

The number of output channels corresponds to the number of feature maps produced by a convolutional layer.

However, more feature channels do not automatically imply better classification performance.

---

## 3. Visualizing Convolutional Feature Maps

Developed and used a reusable visualization function to inspect intermediate feature maps.

The visualization process involved:

- Selecting an activation tensor.
- Extracting individual feature channels.
- Converting tensors into NumPy arrays.
- Displaying feature maps with Matplotlib.
- Comparing spatial patterns across network layers.

Examined a first-block feature map containing localized regions of relatively strong activation surrounded by areas of weak or zero activation.

The observed feature map contained prominent response regions toward the upper and lower portions of the image.

These results demonstrated that convolutional filters can produce spatially selective responses even before training.

However, the randomly initialized filters have not learned to identify meaningful land-use characteristics.

### Interpretation

A feature map may exhibit recognizable spatial structure without representing a learned semantic feature.

After training, it may become possible to identify filters that respond consistently to patterns such as edges, vegetation textures, field boundaries, or built structures.

The present experiment establishes a useful baseline for future comparison with the trained network.

---

## 4. Investigating ReLU and Activation Sparsity

Reviewed the rectified linear unit activation function:

\[
\boxed{\operatorname{ReLU}(x)=\max(0,x)}
\]

ReLU replaces negative activation values with zero while preserving positive values.

Verified the mathematical behavior using PyTorch tensor operations.

Investigated activation sparsity by examining regions of zero-valued activations.

The displayed feature map contained extensive dark regions, indicating low or zero activations in those areas.

### Why ReLU Matters

Convolutional layers perform affine transformations of their inputs.

ReLU introduces nonlinearity into the network.

Without nonlinear activation functions, a sequence of affine transformations would remain equivalent to a single affine transformation.

Nonlinear activation functions therefore allow neural networks to represent more complex relationships.

### Important Limitation

Although the feature-map visualization showed substantial inactive regions, the numerical zero-activation fractions for all three convolutional blocks were not recorded in the shared results.

Consequently, no conclusion was drawn about whether sparsity systematically increased or decreased with network depth.

### Key Takeaway

ReLU changes the numerical representation of feature maps and allows the network to learn nonlinear relationships.

Activation sparsity is a measurable property that can be investigated during future experiments.

---

## 5. Understanding Max Pooling

Investigated how max pooling reduces spatial resolution while preserving the strongest activation in each local region.

Used a 2 × 2 max-pooling operation with stride 2.

The transformation reduces each nonoverlapping 2 × 2 region to a single maximum value.

A 64 × 64 feature map becomes:

\[
\boxed{32\times32}
\]

The number of spatial positions decreases from:

\[
64\times64=4096
\]

to:

\[
32\times32=1024
\]

This represents a:

\[
\boxed{75\%\text{ reduction in spatial positions}}
\]

Max pooling does not introduce additional trainable parameters.

### Numerical Verification

Reproduced max-pooling calculations using a small numerical matrix and PyTorch's `nn.MaxPool2d`.

Verified that the operation selected the maximum value from each pooling region.

This connected the mathematical definition of max pooling with its actual PyTorch implementation.

---

## 6. Measuring the Effect of Max Pooling

Compared the activation values of a feature map before and after max pooling.

The actual results were:

| Measurement | Before Pooling | After Pooling |
|---|---:|---:|
| Spatial dimensions | 64 × 64 | 32 × 32 |
| Mean activation | 0.012738353 | 0.019265158 |
| Maximum activation | 0.44328183 | 0.44328183 |

### Change in Mean Activation

The percentage increase was calculated as:

\[
\frac{0.019265158-0.012738353}{0.012738353}
\times100
\]

\[
\boxed{\approx51.2\%}
\]

The average activation increased by approximately 51.2%.

This occurred because max pooling retained the largest activation from each local region rather than averaging all original values.

### Maximum Activation Preservation

The global maximum remained:

\[
\boxed{0.44328183}
\]

before and after pooling.

This result is consistent with nonoverlapping max pooling that covers the complete feature map.

### Interpretation

Max pooling reduces spatial resolution without necessarily reducing activation magnitude.

It preserves the strongest local responses but discards information contained in the remaining values.

This is an important architectural tradeoff.

Spatial downsampling reduces computational requirements in later layers, but excessive downsampling may remove useful fine-grained information.

For satellite imagery, small roads, buildings, and field boundaries may contain important classification features.

### Key Takeaway

Pooling changes how spatial information is represented rather than simply making all activation values smaller.

---

## 7. Investigating Receptive Fields

Studied how the theoretical receptive field grows as information passes through successive convolutional and pooling operations.

The receptive field describes the region of the original input that can influence a particular feature-map activation.

Used the recursive relationships:

\[
r_l=r_{l-1}+(k_l-1)j_{l-1}
\]

\[
j_l=j_{l-1}s_l
\]

Where:

- \(r_l\): Receptive-field size.
- \(k_l\): Kernel size.
- \(j_l\): Effective stride, or jump.
- \(s_l\): Layer stride.

### Calculated Results

| Layer | Kernel | Stride | Receptive Field | Jump |
|---|---:|---:|---:|---:|
| Conv1 | 3 | 1 | 3 | 1 |
| Pool1 | 2 | 2 | 4 | 2 |
| Conv2 | 3 | 1 | 8 | 2 |
| Pool2 | 2 | 2 | 10 | 4 |
| Conv3 | 3 | 1 | 18 | 4 |
| Pool3 | 2 | 2 | 22 | 8 |

The final convolutional block has a theoretical receptive field of:

\[
\boxed{22\times22\text{ input pixels}}
\]

The effective stride is eight input pixels between adjacent feature-map positions.

### Interpretation

Although the network uses relatively small convolutional kernels, stacking layers allows deeper activations to depend on larger regions of the original image.

This helps explain how CNNs can combine local patterns into representations that contain broader spatial information.

The theoretical receptive field describes the maximum architectural input dependency, not necessarily the region that contributes most strongly to a particular activation.

Global average pooling subsequently aggregates information across all positions of the final feature maps.

### Connection to Linear Algebra

This experiment reinforced the importance of composing transformations.

Individual convolutional operations act on local neighborhoods, but successive layers produce increasingly complex mappings whose dependencies extend across larger input regions.

---

## 8. Investigating Trainable Parameters

Calculated the trainable parameters in each major layer of the CNN.

For a convolutional layer with bias:

\[
P=C_{out}(C_{in}K_hK_w+1)
\]

Where:

- \(C_{in}\): Number of input channels.
- \(C_{out}\): Number of output channels.
- \(K_h,K_w\): Kernel dimensions.

### Actual Parameter Counts

| Layer | Parameters | Percentage of Total |
|---|---:|---:|
| Conv1 | 896 | 0.95% |
| Conv2 | 18,496 | 19.56% |
| Conv3 | 73,856 | 78.12% |
| Classification head | 1,290 | 1.36% |
| **Total** | **94,538** | **100%** |

The third convolutional layer contains the majority of the network's trainable parameters.

### Interpretation

Deeper convolutional layers often contain more parameters because they operate on larger numbers of input and output channels.

In this architecture, the third convolution combines 64 input channels with 128 output filters.

Even though the spatial resolution decreases through the network, the number of trainable parameters increases substantially.

This demonstrated that spatial resolution and model parameter count are separate architectural properties.

### Key Takeaway

Model complexity depends heavily on layer configuration and channel dimensions, not simply the number of layers.

---

## 9. Comparing Network Capacity

Investigated how changing convolutional channel widths affects the number of trainable parameters.

Compared three hypothetical architectures.

| Architecture | Channel Widths | Parameters |
|---|---|---:|
| Small | 16 → 32 → 64 | 24,010 |
| Current | 32 → 64 → 128 | 94,538 |
| Wide | 64 → 128 → 256 | 375,418 |

The current architecture contains 94,538 trainable parameters.

Doubling the channel widths produces:

\[
\frac{375418}{94538}\approx3.97
\]

Therefore:

\[
\boxed{\text{Approximately }3.97\times\text{ as many parameters}}
\]

### Interpretation

The parameter increase is much greater than a factor of two because convolutional parameter counts depend on both input and output channel dimensions.

When both dimensions double, the parameter count of a convolutional layer grows approximately fourfold, aside from bias terms.

Increasing channel widths may give a model more representational capacity.

However, additional parameters can increase:

- Computational requirements.
- Memory consumption.
- Training time.
- Overfitting risk.

The relationship between capacity and classification accuracy must be evaluated experimentally.

### Architectural Decision

Retained the original 94,538-parameter CNN as the initial baseline.

The wider and smaller architectures were used for analytical comparison rather than model training.

This keeps the current project focused on understanding and evaluating one architecture before introducing additional complexity.

---

## 10. Skills Practiced

### PyTorch and CNN Development

- Inspecting intermediate model activations.
- Working with `nn.Sequential`.
- Performing forward passes without gradient tracking.
- Extracting feature-map tensors.
- Applying ReLU.
- Using `nn.MaxPool2d`.
- Verifying pooling behavior.
- Inspecting network modules.
- Counting trainable parameters.

### Mathematical Analysis

- Receptive-field calculations.
- Effective stride calculations.
- Convolutional parameter formulas.
- Tensor dimension analysis.
- Percentage-change calculations.
- Comparing model widths.
- Understanding nonlinear transformations.

### Visualization

- Plotting feature maps.
- Comparing activations before and after pooling.
- Using consistent color scales.
- Visualizing layer parameter counts.
- Comparing architectural capacity with bar charts.

### Research and Interpretation

- Quantifying pooling effects.
- Distinguishing untrained activations from learned features.
- Interpreting activation sparsity.
- Understanding representational capacity.
- Documenting architectural limitations.
- Connecting empirical results to mathematical explanations.

---

## 11. Key Takeaways

Convolutional feature maps represent spatial responses produced by learned or randomly initialized filters.

ReLU introduces nonlinearity and can create sparse activation patterns.

Max pooling reduces spatial dimensions while preserving strong local responses.

In the measured experiment, max pooling reduced spatial positions by 75%, increased mean activation by approximately 51.2%, and preserved the global maximum.

Receptive fields grow as convolutional and pooling operations are composed.

The final convolutional block has a theoretical receptive field of 22 × 22 input pixels.

The deepest convolutional layer accounts for approximately 78% of the model's trainable parameters.

Increasing convolutional channel widths can dramatically increase parameter count.

Larger models may have greater representational capacity, but this does not guarantee better classification accuracy.

Feature maps produced by an untrained network should not be interpreted as meaningful learned representations.

---

## 12. Connection to Previous Work

### Notebook 01 — Computer Vision Fundamentals

Introduced RGB imagery, tensor representations, and basic image transformations.

### Notebook 02 — Convolutional Mathematics

Developed the mathematical foundations of convolution, feature maps, activation functions, and multichannel processing.

### Notebook 03 — EuroSAT Dataset Preparation

Established the reproducible data pipeline required to provide normalized satellite imagery to the CNN.

### Notebook 04 — CNN Development

Exercises 4A and 4B established the CNN architecture.

Exercise 4C investigated the internal behavior of that architecture through numerical measurements, feature-map visualization, receptive-field analysis, and parameter comparisons.

This progression connected theoretical understanding to practical model implementation.

---

## 13. Relevance to Future CNN Training

Today's work provides a foundation for interpreting the behavior of the CNN after training.

Once the model has learned from EuroSAT images, the same activation-extraction and visualization techniques can be repeated.

Comparing trained and untrained activations may reveal differences in spatial selectivity and feature representations.

Receptive-field analysis will help evaluate whether the network can capture relevant structures at different spatial scales.

Parameter-count analysis will provide context for comparing the initial CNN against larger or more advanced architectures.

These techniques will also be useful when investigating overfitting, regularization, transfer learning, and model interpretability.

---

## 14. Next Steps

Continue Notebook 04 with **Exercise 4D — Classification Head and Logits**.

The next exercise will investigate:

1. How convolutional feature representations are converted into class scores.
2. Global average pooling.
3. The linear classification head.
4. The meaning of logits.
5. Softmax probabilities.
6. Predicted class indices.
7. Confidence scores and their limitations.
8. The relationship between logits and cross-entropy loss.

The immediate goal remains building a complete understanding of the custom CNN before beginning model training.

---

## Session Summary

Completed Exercise 4C of Notebook 04, investigating convolutional feature maps, activation functions, max pooling, receptive fields, and network capacity.

Visualized the internal behavior of the custom CNN and measured the effects of spatial downsampling.

Verified that max pooling preserved a maximum activation of 0.44328183 while increasing average activation from 0.012738353 to 0.019265158.

Calculated a final-block theoretical receptive field of 22 × 22 input pixels.

Verified that the model contains 94,538 trainable parameters, with approximately 78% concentrated in the third convolutional layer.

Compared alternative channel-width configurations and investigated how architectural changes influence model complexity.

Strengthened practical understanding of convolutional network structure, numerical verification, and mathematical interpretation.

**Current milestone:** Notebook 04 — Exercises 4A through 4C completed.

**Next milestone:** Exercise 4D — Classification Head, Logits, and Softmax Probabilities.

# Learning Log — December 30, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `04_first_cnn_architecture.ipynb`  
**Phase:** 3 — CNN Development and Training  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, NumPy, pandas, Matplotlib  
**Status:** Exercise 4D Completed — 4 of 10 Notebook Exercises Complete

---

## 1. Today's Objectives

Continued working on Project 02 of my data science and machine-learning portfolio development plan.

Completed **Exercise 4D — Classification Head, Logits, and Softmax Probabilities**, focusing on how a convolutional neural network transforms extracted image features into classification predictions.

The exercise investigated global average pooling, linear transformations, raw classification scores, softmax probabilities, prediction confidence, and cross-entropy loss.

The primary objective was to develop a mathematical and computational understanding of the CNN's classification pipeline before beginning model training.

This work built directly upon Exercises 4A–4C, which established the CNN architecture and investigated convolutional feature maps, activation functions, pooling operations, receptive fields, and model capacity.

The CNN remains untrained, so the experiments examined its forward computation using randomly initialized parameters rather than evaluating learned classification ability.

---

## 2. Investigating Global Average Pooling

Reviewed how global average pooling converts the final convolutional feature maps into a compact feature representation.

The third convolutional block produces 128 feature maps with spatial dimensions of 8 × 8.

Each image therefore contains:

\[
128\times8\times8=8192
\]

activation values before global average pooling.

The pooling operation calculates the mean of the 64 spatial positions within each channel:

\[
g_c=\frac{1}{64}\sum_{i=1}^{8}\sum_{j=1}^{8}X_{c,i,j}
\]

This reduces the representation to 128 features per image.

### Observed Feature-Vector Statistics

| Statistic | Value |
|---|---:|
| Number of features | 128 |
| Mean activation | 0.047035 |
| Standard deviation | 0.045943 |
| Minimum activation | 0.000000 |
| Maximum activation | 0.203258 |

Visualized the 128-dimensional feature vector and examined its activation distribution.

The feature values varied substantially, with many relatively small activations and several stronger responses.

These values were generated by randomly initialized convolutional filters and should not yet be interpreted as learned semantic representations.

### Parameter Efficiency

Without global average pooling, flattening the entire final feature map would produce 8,192 features.

A linear classifier mapping those features to ten classes would require:

\[
8192\times10+10=81,930
\]

parameters.

With global average pooling, the classification head requires:

\[
128\times10+10=\boxed{1290}
\]

parameters.

This represents approximately a 98.4% reduction in classification-head parameters.

**Key takeaway:** Global average pooling provides a compact representation that greatly reduces the parameter requirements of the final classification layer.

---

## 3. Understanding the Linear Classification Head

Investigated how the CNN transforms its 128-dimensional feature vector into ten classification scores.

The classification head uses:

```python
nn.Linear(128, 10)
```

The mathematical operation is:

\[
\boxed{\mathbf{z}=W\mathbf{x}+\mathbf{b}}
\]

Where:

- \(\mathbf{x}\in\mathbb{R}^{128}\): Feature vector.
- \(W\in\mathbb{R}^{10\times128}\): Weight matrix.
- \(\mathbf{b}\in\mathbb{R}^{10}\): Bias vector.
- \(\mathbf{z}\in\mathbb{R}^{10}\): Output logits.

Each class has a separate weight vector and bias.

Verified that the classification layer's output agreed with the equivalent explicit matrix multiplication using its stored parameters.

The classification head contains:

\[
\boxed{1290\text{ trainable parameters}}
\]

### Connection to Linear Algebra

This exercise provided a direct application of matrix multiplication and affine transformations.

For a batch of \(N\) feature vectors, the classification operation can be expressed as:

\[
Z=XW^T+b
\]

Where:

\[
X\in\mathbb{R}^{N\times128}
\]

and:

\[
Z\in\mathbb{R}^{N\times10}
\]

This reinforced the practical importance of understanding matrix dimensions and transformations when implementing neural networks.

---

## 4. Investigating Classification Logits

Examined the raw classification scores produced by the untrained CNN.

For a single image, the output tensor had the shape:

```text
torch.Size([1, 10])
```

The observed logits were approximately:

```text
[ 0.0309, -0.1177, -0.0090,  0.0120, -0.0572,
  0.0091, -0.0619,  0.0334,  0.1295, -0.0070 ]
```

These values correspond to the ten EuroSAT classes.

The highest logit was associated with River:

\[
z_{\text{River}}\approx0.1295
\]

The lowest was associated with Forest:

\[
z_{\text{Forest}}\approx-0.1177
\]

### Key Concepts

Logits are raw, unnormalized classification scores.

They may be positive, negative, or zero.

They are not restricted to the interval from zero to one, and their sum is not required to equal one.

The class associated with the highest logit is the model's predicted class.

**Key takeaway:** Logits represent relative class scores rather than calibrated probabilities.

---

## 5. Implementing Softmax

Investigated how softmax transforms logits into a normalized probability distribution.

The softmax function is:

\[
\boxed{
p_i=\frac{e^{z_i}}{\sum_{j=1}^{C}e^{z_j}}
}
\]

Where \(C\) is the number of possible classes.

For EuroSAT:

\[
C=10
\]

Softmax produces nonnegative values that sum to one.

### Manual Softmax Verification

Used an example logit vector:

\[
\mathbf{z}=[2,1,0]
\]

The calculated probabilities were:

\[
\mathbf{p}\approx[0.6652,0.2447,0.0900]
\]

Verified that the manual calculation agreed with PyTorch's `F.softmax()` implementation.

Also investigated a numerically stable softmax calculation by subtracting the maximum logit before exponentiation.

This demonstrated why numerical stability matters when working with exponential functions.

### Key Takeaway

Softmax preserves the ordering of logits while converting them into a normalized probability distribution.

---

## 6. Analyzing Actual CNN Probabilities

Applied softmax to the untrained CNN's logits.

The observed probability distribution was:

| Class | Probability |
|---|---:|
| River | 11.4023% |
| Residential | 10.3581% |
| AnnualCrop | 10.3326% |
| Highway | 10.1383% |
| Pasture | 10.1092% |
| SeaLake | 9.9476% |
| HerbaceousVegetation | 9.9282% |
| Industrial | 9.4609% |
| PermanentCrop | 9.4169% |
| Forest | 8.9058% |

The probabilities were relatively close to a uniform distribution across ten classes.

A perfectly uniform distribution would assign:

\[
p_i=0.10
\]

to each category.

Because the CNN has not been trained, its output probabilities reflect random initialization rather than learned distinctions among land-use classes.

The resulting probability chart provided a useful baseline visualization for later comparisons with the trained model.

### Predicted Class

The highest-scoring class was:

\[
\boxed{\text{River}}
\]

with class index:

\[
\boxed{8}
\]

and maximum probability:

\[
\boxed{11.4023\%}
\]

Verified that applying `argmax` directly to the logits produced the same predicted class as applying it to softmax probabilities.

**Key takeaway:** Softmax is not required when the only objective is to identify the highest-scoring class.

---

## 7. Investigating Prediction Confidence

Examined how multiplying logits by positive scaling factors changes the resulting softmax probabilities.

Used a three-class example and compared scaling factors of 0.5, 1, 2, and 5.

### Experimental Results

| Logit Scale | Predicted Class Index | Maximum Probability |
|---|---:|---:|
| 0.5 | 0 | 0.5065 |
| 1.0 | 0 | 0.6652 |
| 2.0 | 0 | 0.8668 |
| 5.0 | 0 | 0.9933 |

The predicted class remained unchanged throughout the experiment.

However, the maximum probability increased dramatically as logit magnitude increased.

At a scaling factor of five, the maximum predicted probability reached approximately 99.33%.

### Interpretation

Softmax confidence depends on the relative magnitude of class scores.

A model can assign a very high probability to a class without that prediction necessarily being correct.

This experiment introduced an important distinction between confidence and accuracy.

It also provided an introduction to probability calibration, which may become relevant when evaluating trained models.

**Key takeaway:** A high softmax probability should not automatically be interpreted as a reliable probability of correctness.

---

## 8. Investigating Cross-Entropy Loss

Studied how multiclass cross-entropy measures the probability assigned to the correct class.

For a single observation:

\[
\boxed{L=-\log(p_y)}
\]

Where \(p_y\) represents the predicted probability assigned to the true class.

A higher probability assigned to the correct class produces a lower loss.

A lower probability assigned to the correct class produces a higher loss.

### Manual Cross-Entropy Verification

The manual calculation produced:

\[
L_{\text{manual}}\approx0.41702998
\]

PyTorch's `nn.CrossEntropyLoss()` produced:

\[
L_{\text{PyTorch}}\approx0.41702998
\]

The numerical agreement verified that the loss implementation was consistent with the expected mathematics.

### Actual Untrained CNN Loss

Applied cross-entropy loss to the untrained CNN's logits and the true label of the selected validation image.

The observed loss was:

\[
\boxed{L_{\text{untrained}}\approx2.26987}
\]

For comparison, a uniform ten-class probability distribution produces:

\[
L=-\log(0.1)
\]

\[
\boxed{L\approx2.30259}
\]

The observed loss was relatively close to this reference value.

However, it represented the loss for a single image and should not be interpreted as an evaluation of the model's generalization performance.

### Important Implementation Lesson

PyTorch's `nn.CrossEntropyLoss()` accepts raw logits directly.

It internally performs the necessary numerical operations corresponding to log-softmax and negative log likelihood.

Therefore, softmax should not be applied to the CNN's outputs before passing them to `CrossEntropyLoss`.

This distinction will be essential when implementing the training loop.

---

## 9. Building a Prediction Inspection Function

Developed a reusable `inspect_prediction()` function for examining individual CNN predictions.

The function:

- Accepts a model and image tensor.
- Determines the model's device.
- Performs a forward pass without gradient tracking.
- Extracts raw logits.
- Calculates softmax probabilities.
- Identifies the predicted class.
- Retrieves the maximum predicted probability.
- Returns the results in a structured dictionary.

The function successfully identified River as the predicted class and verified the expected tensor dimensions.

This utility will be useful after training when examining individual predictions and misclassified examples.

---

## 10. Verifying Batch Classification

Tested the CNN using a complete batch of normalized EuroSAT satellite images.

The observed tensor dimensions were:

| Tensor | Shape |
|---|---|
| Input batch | `(32, 3, 64, 64)` |
| Logits | `(32, 10)` |
| Predicted classes | `(32,)` |

These results confirmed that the CNN produces ten logits for every image in a batch.

Verified that the predicted class tensor contained one class index per input image.

The batch classification verification passed.

### Key Takeaway

The complete forward classification pipeline is structurally functional and compatible with the batched image data prepared in Notebook 03.

The next major step will be teaching the network to produce meaningful classifications through optimization.

---

## 11. Skills Practiced

**PyTorch and Neural Networks**
- Global average pooling.
- Tensor flattening.
- Working with linear classification layers.
- Inspecting model weights and biases.
- Performing forward passes.
- Extracting classification logits.
- Applying softmax.
- Using `argmax`.
- Calculating cross-entropy loss.
- Building reusable prediction utilities.

**Mathematics**
- Affine transformations.
- Matrix multiplication.
- Tensor dimension analysis.
- Exponential functions.
- Softmax normalization.
- Logarithmic loss functions.
- Numerical stability.
- Probability distributions.

**Data Analysis and Visualization**
- Inspecting feature-vector statistics.
- Creating class probability tables.
- Sorting predictions.
- Visualizing softmax distributions.
- Plotting confidence changes.
- Interpreting numerical verification results.

**Machine-Learning Methodology**
- Distinguishing logits from probabilities.
- Understanding untrained model behavior.
- Distinguishing confidence from correctness.
- Recognizing the limitations of single-image evaluation.
- Preparing for loss-based optimization.

---

## 12. Key Takeaways

Global average pooling transforms convolutional feature maps into a compact feature vector.

The classification head applies a learned affine transformation to convert 128 features into ten logits.

Logits are raw class scores, not probabilities.

Softmax converts logits into a normalized probability distribution without changing class ranking.

The predicted class can be identified directly from the logits using `argmax`.

Softmax confidence can change substantially when logit magnitudes change, even if the predicted class remains the same.

Cross-entropy penalizes low probability assigned to the true class.

PyTorch's `CrossEntropyLoss` accepts raw logits and class-index labels.

A successful forward pass confirms computational correctness but does not demonstrate predictive skill.

---

## 13. Connection to Previous Work

### Linear Algebra

The classification head provided a direct application of matrix multiplication, vector spaces, and affine transformations.

### Notebook 02 — Convolutions and Feature Maps

Earlier experiments explained how convolutional operations extract and transform image features.

### Notebook 03 — EuroSAT Dataset Preparation

Established the image preprocessing and batching pipeline required to supply normalized satellite images to the CNN.

### Notebook 04 — CNN Architecture

Exercises 4A–4C established and investigated the network's feature extraction stages.

Exercise 4D completed the investigation of how those features are transformed into classification outputs and loss values.

---

## 14. Relevance to Future CNN Training

The experiments completed today establish the mathematical foundation for the upcoming training loop.

The model now has a verified forward classification pipeline.

During training, cross-entropy loss will provide the optimization objective.

Backpropagation will calculate gradients of that loss with respect to the network's parameters.

An optimizer will use those gradients to update the model's weights.

Over successive training iterations, the goal will be to increase the scores assigned to correct land-use categories and improve classification performance on unseen images.

The untrained probability distribution and single-image loss recorded today provide reference observations for examining changes after training.

---

## 15. Next Steps

Continue Notebook 04 with **Exercise 4E — Complete Model Design**.

The upcoming exercises will focus on:

1. Reviewing the complete CNN architecture.
2. Verifying model structure and tensor dimensions.
3. Confirming parameter counts.
4. Selecting a loss function and optimizer.
5. Implementing the training and validation loops.
6. Performing the first GPU training experiment.
7. Evaluating initial classification performance.

The immediate priority is to establish a reliable and reproducible training workflow using the current CNN architecture.

---

## Session Summary

Completed Exercise 4D of Notebook 04, investigating how a convolutional neural network converts feature representations into multiclass classification outputs.

Analyzed global average pooling, the linear classification head, logits, softmax probabilities, confidence scaling, and cross-entropy loss.

Verified the classification head's 1,290 parameters and its mapping from 128 features to ten class scores.

Observed an untrained CNN probability distribution with River as the highest-scoring category at approximately 11.40%.

Verified that manual cross-entropy calculations matched PyTorch and measured an untrained single-image loss of approximately 2.26987.

Developed and validated a reusable prediction inspection function and confirmed successful batch classification.

Strengthened understanding of the mathematical relationship between CNN feature representations, linear transformations, probabilities, and optimization objectives.

**Current milestone:** Notebook 04 — Exercises 4A through 4D completed.

**Next milestone:** Exercise 4E — Complete Model Design.

# Learning Log — December 31, 2026

**Project:** 02 — Deep Learning for Satellite Image Classification  
**Notebook:** `04_first_cnn_architecture.ipynb`  
**Phase:** 3 — CNN Development and Training  
**Hardware:** NVIDIA DGX Spark  
**Frameworks:** Python, PyTorch, torchvision, pandas, NumPy  
**Status:** Exercise 4E Completed — 5 of 10 Notebook Exercises Complete

---

## 1. Today's Objectives

Continued working on Project 02 of my data science and machine-learning portfolio development plan.

Completed **Exercise 4E — Complete CNN Model Design and Baseline Configuration**, focusing on reviewing, formalizing, and documenting the custom convolutional neural network developed throughout Notebook 04.

Previous exercises established the network architecture, examined its intermediate feature maps, investigated pooling and receptive fields, and explored how the classification head converts learned representations into logits.

The primary objective of Exercise 4E was to consolidate those concepts into a clearly defined, reproducible baseline architecture suitable for future training and evaluation.

Rather than introducing additional architectural complexity, this exercise emphasized model organization, controlled initialization, interface validation, and experimental reproducibility.

## 2. Reviewing the Complete CNN Architecture

Reviewed the structure of the custom EuroSAT convolutional neural network.

The architecture contains three convolutional feature extraction blocks followed by global average pooling and a linear classification head.

Each convolutional block consists of:

- A 3 × 3 convolutional layer.
- A ReLU activation.
- A 2 × 2 max-pooling operation.

The network progressively increases the number of feature channels while reducing spatial resolution.

### Architecture Summary

| Stage | Operation | Output Shape (Batch Size 32) |
|---|---|---|
| Input | Normalized RGB images | (32, 3, 64, 64) |
| Block 1 | Conv 3→32, ReLU, MaxPool | (32, 32, 32, 32) |
| Block 2 | Conv 32→64, ReLU, MaxPool | (32, 64, 16, 16) |
| Block 3 | Conv 64→128, ReLU, MaxPool | (32, 128, 8, 8) |
| Global Pool | Adaptive Average Pooling | (32, 128, 1, 1) |
| Flatten | Feature vector | (32, 128) |
| Classifier | Linear 128→10 | (32, 10) |

The channel progression is:

\[
\boxed{3\rightarrow32\rightarrow64\rightarrow128}
\]

The spatial progression is:

\[
\boxed{64\rightarrow32\rightarrow16\rightarrow8}
\]

The architecture contains 94,538 trainable parameters.

This remains a deliberately compact model intended to establish an understandable experimental baseline before investigating more advanced CNN architectures.

## 3. Understanding Architectural Design Decisions

Reviewed the rationale behind the individual components of the network.

### Three Convolutional Blocks

The three-block structure provides multiple stages of hierarchical feature extraction without creating an excessively deep model.

Each convolution combines information from local spatial neighborhoods.

Successive layers can incorporate information from larger regions of the original image.

In Exercise 4C, the final convolutional block was calculated to have a theoretical receptive field of:

\[
\boxed{22\times22\text{ input pixels}}
\]

This provides broader spatial context than an individual convolutional kernel.

### Increasing Channel Widths

The network increases the number of feature channels as spatial resolution decreases.

This allows deeper layers to produce more distinct feature representations.

The number of channels and spatial dimensions represent different properties of the tensor.

Increasing channel width does not restore spatial information lost through downsampling.

### ReLU Activation

ReLU introduces nonlinearity:

\[
\operatorname{ReLU}(x)=\max(0,x)
\]

Without nonlinear activation functions, a sequence of affine transformations would remain equivalent to a single affine mapping.

### Max Pooling

Each pooling operation reduces height and width by half.

Pooling preserves strong local activations while reducing the number of spatial positions processed by subsequent layers.

However, spatial downsampling also discards information that may be useful for identifying small roads, buildings, or field boundaries.

### Global Average Pooling

Global average pooling reduces the final 128 feature maps into a 128-dimensional feature vector.

This substantially reduces the number of parameters required in the classification head.

Without global average pooling, a direct linear mapping from the flattened 8,192 features to ten classes would require:

\[
8192\times10+10=81,930
\]

parameters.

With global average pooling:

\[
128\times10+10=\boxed{1290}
\]

parameters.

This represents approximately a 98.4% reduction in classification-head parameters.

The tradeoff is that global average pooling removes information about the precise spatial locations of the final feature activations.

### Regularization Decisions

The initial baseline does not include batch normalization or dropout.

These techniques may be valuable in future experiments, but they will be evaluated after establishing the performance of the simpler architecture.

**Key takeaway:** Architectural choices should be justified in terms of representational capacity, computational cost, and their potential effect on generalization.

## 4. Formalizing the Model Input/Output Contract

Developed a clear definition of the model's expected inputs and outputs.

### Input Contract

The CNN accepts normalized RGB image batches represented as:

\[
\boxed{X\in\mathbb{R}^{N\times3\times64\times64}}
\]

Where:

- \(N\) is the batch size.
- 3 represents the RGB color channels.
- 64 × 64 represents image resolution.

The input tensors use `torch.float32` and are normalized using the RGB means and standard deviations calculated from the training partition in Notebook 03.

### Output Contract

The CNN produces ten classification logits per image:

\[
\boxed{Z\in\mathbb{R}^{N\times10}}
\]

The `forward()` method returns raw logits rather than softmax probabilities.

This allows the model to be used directly with PyTorch's `nn.CrossEntropyLoss()` during training.

### Model Validation

Developed a reusable input/output contract verification function.

The function checks:

- Correct tensor dimensionality.
- Three RGB input channels.
- Expected image resolution.
- Floating-point input representation.
- Finite input values.
- Correct number of output logits.
- Finite model outputs.

These checks help detect incompatibilities before model training.

**Key takeaway:** A consistent model interface makes it easier to reuse training and evaluation code across multiple architectures.

## 5. Investigating Model Initialization

Explored how random initialization affects the starting parameters of a neural network.

Created multiple instances of the CNN using controlled random seeds.

Compared models initialized using identical seeds and models initialized using different seeds.

The experiments demonstrated how random-number generation influences initial parameter values.

### Reproducible Initialization

A fixed seed can be used to reproduce the initial weights under equivalent model construction conditions.

For example:

```python
torch.manual_seed(42)

model_a = EuroSATSimpleCNN(num_classes=10)

torch.manual_seed(42)

model_b = EuroSATSimpleCNN(num_classes=10)
```

These models are expected to receive identical initial parameter values when created in the same environment under equivalent conditions.

A different seed generally produces different parameters.

### Why Initialization Matters

The initial model weights influence its untrained predictions and subsequent optimization trajectory.

Different initializations can lead to differences in training convergence and final model performance.

Controlled initialization is therefore useful when comparing optimizers, learning rates, and other training configurations.

However, initialization is only one component of reproducibility.

Other sources of randomness include:

- DataLoader shuffling.
- Image augmentation.
- Random-number generators.
- CUDA operations.
- Software and hardware configurations.

**Key takeaway:** Reproducible initialization is an important component of controlled experimentation, but it does not guarantee complete training determinism.

## 6. Developing a Reusable Model Factory

Implemented a `build_baseline_cnn()` function to standardize model construction.

The factory accepts:

- Number of output classes.
- Initialization seed.
- Target compute device.

It creates a new `EuroSATSimpleCNN` instance, initializes its parameters reproducibly, and transfers it to the selected device.

The implementation uses a temporary random-number generator scope to reduce interference with unrelated CPU random operations.

### Benefits of the Model Factory

**Consistency:** Every experiment can construct the same baseline architecture.

**Reproducibility:** Initial weights can be controlled through the model seed.

**Modularity:** Model construction is separated from data loading, training, and evaluation.

**Maintainability:** Architectural changes can be managed centrally.

**Experimental isolation:** Independent experiments can begin from fresh model instances instead of unintentionally continuing from previously updated parameters.

This is especially important when evaluating different training strategies.

For example, comparing two optimizers is more meaningful when the experiments use equivalent initial model weights, dataset partitions, and preprocessing configurations.

## 7. Establishing the Baseline Model

Formally designated the initial architecture as:

`eurosat_simple_cnn_v1`

### Baseline Configuration

| Property | Value |
|---|---|
| Model name | eurosat_simple_cnn_v1 |
| Architecture | EuroSATSimpleCNN |
| Input channels | 3 |
| Input resolution | 64 × 64 |
| Convolutional blocks | 3 |
| Output channels | 32, 64, 128 |
| Kernel size | 3 × 3 |
| Padding | 1 |
| Activation | ReLU |
| Spatial pooling | 2 × 2 MaxPool |
| Global pooling | AdaptiveAvgPool2d((1, 1)) |
| Classification head | Linear 128→10 |
| Output | 10 raw logits |
| Batch normalization | Not included |
| Dropout | Not included |
| Initialization seed | 42 |
| Trainable parameters | 94,538 |
| Training status | Untrained |

The baseline was intentionally kept unchanged from the architecture developed in Exercises 4A and 4B.

This provides a consistent reference for future experiments.

### Baseline Philosophy

The purpose of the first model is to establish a reliable, measurable starting point.

A larger architecture is not automatically better.

Additional complexity should be introduced only after obtaining baseline training and validation results.

This approach helps distinguish genuine improvements from changes that merely increase model size or computational requirements.

## 8. Reviewing Alternative Architectures

Investigated possible modifications to the baseline network.

### Increasing Depth

Adding another convolutional block could increase the effective receptive field and allow additional stages of feature extraction.

However, it would also increase computation and architectural complexity.

### Increasing Width

Increasing convolutional channel counts could provide additional representational capacity.

In Exercise 4C, doubling the channel widths increased trainable parameters by approximately four times.

This demonstrated how model width can substantially affect parameter count.

### Batch Normalization

Batch normalization may improve optimization behavior in some architectures.

However, it introduces additional considerations regarding batch statistics and training versus evaluation behavior.

### Dropout

Dropout can be used as a regularization technique to reduce reliance on particular activations during training.

Its usefulness would need to be evaluated experimentally.

### Alternative Pooling

Average pooling and other downsampling strategies may preserve different characteristics of feature representations.

The choice of pooling method can influence which spatial information is retained or discarded.

### Experimental Design Principle

Changing multiple architectural components simultaneously can make results difficult to interpret.

For example, if accuracy improves after adding a convolutional block, dropout, and batch normalization together, it becomes difficult to identify which modification contributed to the improvement.

A more controlled experimental approach is to establish the baseline and evaluate changes systematically.

## 9. Creating the Model Configuration Artifact

Created a structured configuration dictionary documenting the baseline model architecture.

The configuration includes:

- Model name and architecture.
- Input dimensions.
- Convolutional channel widths.
- Kernel sizes and padding.
- Activation functions.
- Pooling operations.
- Classification head dimensions.
- Regularization settings.
- Initialization seed.
- Trainable parameter count.
- Training status.

The configuration is intended to be preserved in:

```text
results/metrics/eurosat_simple_cnn_v1_config.json
```

This file provides a reproducible record of the baseline architecture.

The configuration complements the dataset preparation artifacts saved in Notebook 03, including the split manifest and training-derived normalization statistics.

Together, these files establish a documented foundation for future training experiments.

## 10. Verifying Model Readiness

Performed model-readiness checks covering the most important architectural requirements.

The checks included:

- Correct model class.
- Three input channels.
- Final convolutional output of 128 channels.
- Classification head input dimension of 128.
- Ten output classes.
- Total trainable parameter count of 94,538.
- Correct forward-pass output dimensions.
- Finite output logits.
- Reproducible model initialization.

The verification procedure provided a final consistency check of the selected baseline design.

This exercise focused on validating the overall model specification.

More detailed parameter and tensor-shape verification will follow in Exercise 4F.

## 11. Skills Practiced

### CNN Architecture
- Reviewing convolutional network design.
- Evaluating architectural tradeoffs.
- Understanding depth and channel width.
- Analyzing pooling strategies.
- Reviewing activation functions.
- Understanding parameter efficiency.
- Establishing a baseline architecture.

### PyTorch
- Working with custom `nn.Module` classes.
- Inspecting model components.
- Constructing reproducible model instances.
- Managing random seeds.
- Verifying trainable parameters.
- Running model contract checks.
- Managing model device placement.

### Python Software Engineering
- Writing reusable model factory functions.
- Separating model construction from execution.
- Creating configuration dictionaries.
- Serializing architecture configurations.
- Developing automated assertions.
- Organizing experiment settings.

### Machine-Learning Methodology
- Reproducible initialization.
- Experimental isolation.
- Baseline development.
- Controlled model comparisons.
- Avoiding unnecessary architectural complexity.
- Documenting model assumptions.
- Preparing reproducible training experiments.

## 12. Key Takeaways

A neural network architecture should be treated as a reproducible experimental specification rather than simply a collection of layers.

The initial EuroSAT CNN provides a manageable balance between model complexity and feature extraction capability.

Increasing feature channels can increase representational capacity, but it also increases parameter counts and computational requirements.

Global average pooling substantially reduces classification-head parameters at the cost of discarding precise spatial-position information.

A well-defined input/output contract improves compatibility between data pipelines, models, and training procedures.

Controlled random initialization is important for reproducible model comparisons.

Reusable model factories reduce duplicated code and help ensure independent experiments begin with fresh parameters.

Documenting architecture configurations provides a consistent reference for later experimentation.

Establishing a reliable baseline should precede more advanced architectural modifications.

## 13. Connection to Previous Work

### Project 01 — Deep Learning for Tabular Data

Project 01 introduced the importance of comparing model configurations, establishing baselines, managing optimization procedures, and evaluating generalization.

Exercise 4E applied similar experimental principles to CNN architecture development.

### Notebook 02 — Convolutions and Feature Maps

Notebook 02 established the mathematical foundations of convolutional operations, tensor dimensions, and multichannel feature extraction.

### Notebook 03 — EuroSAT Dataset Exploration

Notebook 03 established the reproducible training, validation, and test partitions and preprocessing pipeline needed to supply normalized images to the CNN.

### Notebook 04 — Exercises 4A–4D

Exercises 4A–4D introduced the architecture, implemented the model, investigated intermediate feature maps, and examined the conversion from feature representations into classification logits.

Exercise 4E consolidated that work into a reusable experimental baseline.

## 14. Relevance to Future CNN Training

The baseline architecture developed today will serve as the starting point for training experiments on the NVIDIA DGX Spark.

The model factory provides a consistent way to create new CNN instances.

The architecture configuration provides a reference for tracking experimental decisions.

The input/output contract ensures compatibility with the existing EuroSAT DataLoaders.

These components will support experiments involving:

- Loss functions and optimizers.
- Learning rates.
- Training and validation loops.
- Epoch-level performance tracking.
- Early stopping.
- Regularization.
- Model checkpointing.
- Architecture comparisons.
- Transfer learning.

The immediate priority remains establishing a working, evaluated baseline before introducing additional architectural complexity.

## 15. Next Steps

Continue Notebook 04 with **Exercise 4F — Parameter and Shape Verification**.

The next exercise will focus on:

1. Inspecting layer-by-layer tensor dimensions.
2. Verifying convolutional parameter counts.
3. Examining model weights and biases.
4. Testing forward-pass consistency.
5. Checking parameter registration.
6. Investigating gradient flow.
7. Confirming compatibility with EuroSAT image batches.
8. Preparing the model for loss-function and optimizer experiments.

After Exercise 4F, the project will proceed to Exercise 4G, where loss functions, optimizers, and initial training configurations will be established.

## Session Summary

Completed Exercise 4E of Notebook 04, formally establishing the custom EuroSAT CNN as a reproducible baseline architecture.

Reviewed the model's three convolutional blocks, global average pooling, and classification head.

Defined and verified the input/output contract, investigated reproducible initialization, and developed a reusable model factory.

Examined potential architectural improvements while retaining the existing 94,538-parameter design as the initial baseline.

Documented the architecture and prepared its configuration for future experiments.

This session strengthened understanding of CNN architecture design, model organization, reproducibility, and controlled machine-learning experimentation.

**Current milestone:** Notebook 04 — Exercises 4A through 4E completed.

**Next milestone:** Exercise 4F — Parameter and Shape Verification.
