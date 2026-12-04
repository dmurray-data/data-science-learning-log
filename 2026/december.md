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
