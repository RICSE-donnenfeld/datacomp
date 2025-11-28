# Transform Coding

- It is a paradgim used to encode/compress
- Reduce Entropy

# Origins

Signal processing: decomposition in sinuses

- Fourier Transform
    - reversible
    - orthogonal
    - sine wave <-> constant

# Care

We loose information we simply dividing by arbitrary integer

# KarhumenlLoeve Theorem / Principal Components Analysis

Core idea : find the directions of the data

Find eigen vectors of the Covariance matrix to determine directions

Not effective vs :
- uniform data
- ring shaped data
- non convex data

# Exercises 8

## 8.1

1. Same entropy as initial vector for both components.
2. 1rst component does not change entropy. Second component entropy = 0, no information.

# JPEG Standard 1992
(0.) Color Transform + Downsampling of Crominance components
1. Partition the image into 8x8 blocks & flatten them into vectors ( 64-valued vectors..)
2. Apply the DCT (type II) to each block
3. Quantization : 
Features have different quantization
4. Entropy coding

# JPEG 2000 Standard

1. Color transform
2. Apply the DWT Discrete Wavelets Transform : Filters
3. Quantization
4. Reordering by sub-band & Entropy Coding (bitplane Arith. Coding )

