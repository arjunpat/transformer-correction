"""Fixed texts and dataset loading used across experiments."""

from datasets import load_dataset

# Fixed prompt used for the alpha-sweep and Jacobian experiments (Llama-generated
# text about PyTorch conv layers; same as in the original figure code).
PYTORCH_TEXT = """**Using Convolutional Layers in PyTorch**
=====================================================

Convolutional layers are a fundamental component of convolutional neural networks (CNNs) used for image classification, object detection, and other computer vision tasks. In PyTorch, convolutional layers are implemented using the `nn.Conv2d` module.

**Creating a Convolutional Layer**
-------------------------------

To create a convolutional layer in PyTorch, you can use the following code:

```python
import torch
import torch.nn as nn

# Define the convolutional layer
conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
```

*   `in_channels`: The number of input channels (e.g., 3 for RGB images).
*   `out_channels`: The number of output channels (e.g., 64 for a feature map).
*   `kernel_size`: The size of the convolutional kernel (e.g., 3x3).
*   `stride`: The stride of the convolutional kernel (e.g., 1).
*   `padding`: The amount of padding to apply (e.g., 1).

**Example Usage**
-----------------

Here's an example of using a convolutional layer in a PyTorch model:

```python
import torch
import torch.nn as nn

class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv_layer = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        return torch.relu(self.conv_layer(x))

# Initialize the model and input tensor
model = ConvNet()
input_tensor = torch.randn(1, 3, 224, 224)

# Forward pass
output = model(input_tensor)
```

In this example, we define a simple ConvNet model with a single convolutional layer followed by a ReLU activation function. The input tensor has shape `(1, 3, 224, 224)`, representing a batch of 1 image with 3 color channels and size 224x224."""

# Fixed text used for the OLMo 7B checkpoint matrices.
REBECCA_TEXT = """Rebecca and John, two brilliant machine learning researchers, met at a tech conference in San Francisco. Rebecca was presenting her work on GANs for creating art, while John spoke about reinforcement learning in autonomous systems. Intrigued by each other’s ideas, they struck up a conversation that quickly turned into hours of debate and laughter.

Their connection deepened as they collaborated on a project called “Symphony AI,” blending GANs and RL to create evolving AI-generated music. Late-night coding sessions became personal as they shared their passions—John’s for baking and Rebecca’s for hiking.

One evening, during a power outage, they listened to Symphony AI’s hauntingly beautiful composition by candlelight. “It’s us,” John said, likening their partnership to the harmonious interplay of systems. In that quiet moment, their bond turned romantic.

Months later, Symphony AI became a sensation. During their presentation at another conference, John took Rebecca’s hand and said, “This might be the best reinforcement loop of all time.”

Rebecca smiled. “Let’s keep iterating.”

Together, they built not just innovative models but a life of love and discovery."""

# Fixed text used for the OLMo 2 checkpoint matrices.
MUSK_TEXT = """Musk was born in Pretoria, South Africa, to Maye (née Haldeman), a model, and Errol Musk, a businessman and engineer. Musk briefly attended the University of Pretoria before immigrating to Canada at the age of 18, acquiring citizenship through his Canadian-born mother. Two years later he matriculated at Queen's University at Kingston in Canada. Musk later transferred to the University of Pennsylvania and received bachelor's degrees in economics and physics. He moved to California in 1995 to attend Stanford University, but dropped out after two days and, with his brother Kimbal, co-founded the online city guide software company Zip2. The startup was acquired by Compaq for $307 million in 1999. That same year Musk co-founded X.com, a direct bank. X.com merged with Confinity in 2000 to form PayPal. In 2002 Musk acquired US citizenship. That October eBay acquired PayPal for $1.5 billion. Using $100 million of the money he made from the sale of PayPal, Musk founded SpaceX, a spaceflight services company, in 2002.

In 2004, Musk was an early investor who provided most of the initial financing in the electric-vehicle manufacturer Tesla Motors, Inc. (later Tesla, Inc.), assuming the position of the company's chairman. He later became the product architect and, in 2008, the CEO. In 2006, Musk helped create SolarCity, a solar energy company that was acquired by Tesla in 2016 and became Tesla Energy. In 2013, he proposed a hyperloop high-speed vactrain transportation system. In 2015, he co-founded OpenAI, a nonprofit artificial intelligence research company. The following year Musk co-founded Neuralink, a neurotechnology company developing brain–computer interfaces, and The Boring Company, a tunnel construction company. In 2018 the U.S. Securities and Exchange Commission (SEC) sued Musk, alleging that he had falsely announced that he had secured funding for a private takeover of Tesla. To settle the case Musk stepped down as the chairman of Tesla and paid a $20 million fine. In 2022, he acquired Twitter for $44 billion, merged the company into the newly-created X Corp. and rebranded the service as X the following year. In March 2023, Musk founded xAI, an artificial-intelligence company.

Musk's actions and expressed views have made him a polarizing figure.[4] He has been criticized for making unscientific and misleading statements, including COVID-19 misinformation, promoting right-wing conspiracy theories, and "endorsing an antisemitic theory"; he later apologized for the last of these.[5][4][6] His ownership of Twitter has been controversial because of the layoffs of large numbers of employees, an increase in hate speech, misinformation and disinformation posts on the website, and changes to website features, including verification. Musk has been active in American politics as a vocal and financial supporter of Donald Trump, becoming Trump's second-largest individual donor in October 2024."""


def wikitext_docs(min_chars=2000, n_docs=2000, seed=42):
    """Shuffled WikiText-103 documents longer than min_chars, as in the paper."""
    docs = load_dataset(path="Salesforce/wikitext", name="wikitext-103-v1", split="train")
    docs = docs.shuffle(seed=seed)
    collected = []
    for doc in docs:
        text = doc["text"].strip()
        if not text or len(text) < min_chars:
            continue
        collected.append(text)
        if len(collected) > n_docs:
            break
    return collected
