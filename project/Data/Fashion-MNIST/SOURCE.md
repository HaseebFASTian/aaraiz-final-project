# Fashion-MNIST

Zalando Research distributes Fashion-MNIST as four gzip-compressed IDX files. [Publisher and checksums](https://github.com/zalandoresearch/fashion-mnist#get-the-data) · [Original data files](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)

## Verified contents

The training split contains 60,000 grayscale images and the test split contains 10,000. Each image is 28 × 28 unsigned bytes. Each class appears 6,000 times in training and 1,000 times in testing.

| File | Compressed bytes | IDX bytes | Published MD5 |
| --- | ---: | ---: | --- |
| [train-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz) | 26,421,880 | 47,040,016 | `8d4fb7e6c68d591d4c3dfef9ec88bf0d` |
| [train-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz) | 29,515 | 60,008 | `25c81989df183df01b3e8a0aad5dffbe` |
| [t10k-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz) | 4,422,102 | 7,840,016 | `bef4ecab320f06d8554ea6380940ec79` |
| [t10k-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz) | 5,148 | 10,008 | `bb300cfdad3c16e7a12a480ee83cd310` |

The IDX image header has magic number 2051 and contains the image count, height and width. The label header has magic number 2049 and contains the label count. All four headers, decompressed sizes and compressed-file checksums were checked. Label counts were verified for each split.

## Label IDs

| ID | Class |
| ---: | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |
