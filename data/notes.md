# Machine learning

A machine learning program learns a rule from examples. A model trained on past trips might estimate the duration of a new trip from its distance and starting time.

# Features

A feature describes one aspect of an input. For a model that estimates trip duration, distance and departure time are two possible features.

# Labels

A label records the outcome for a training example. In a hypothetical trip lasting 18 minutes, the numerical label is 18 if the model measures duration in minutes.

# Classification

Classification puts an input into a category. A library might train a classifier to assign each book to fiction or nonfiction.

# Regression

Regression estimates a numerical quantity. Forecasting how many minutes a trip will take is a regression task because the size of the prediction matters.

# Training data

Training data supplies the examples a learning algorithm uses to fit a model. In language modeling, a text passage can supply many examples by providing a target after each prefix.

# Validation data

A validation set helps compare training choices. For example, train two models with different learning rates and compare their losses on the same validation examples.

# Test data

A test set measures performance on examples held aside while fitting and selecting a model. Using test scores to keep revising the model can make its final score too optimistic.

# Overfitting

A model can learn details that occur only by chance in its training data. Falling training loss alongside rising validation loss is one warning sign of overfitting.

# Generalization

Generalization describes how well a model applies what it learned to new examples. Test it with unseen inputs that resemble the situations where people will use the model.

# Parameters

Parameters are numbers stored in a model that training can change. The entries of a weight matrix and the values in a bias vector are parameters.

# Loss

A loss function measures the cost of a prediction given its target. A training run usually reports the average loss across a group of examples.

# Gradients

A gradient lists how a small change in each parameter would affect the loss near the current values. Its entries are partial derivatives.

# Backpropagation

Backpropagation computes gradients by working backward from the loss through the network. It applies the chain rule to combine derivatives across layers.

# Learning rate

A learning rate controls the size of a gradient descent update. With the same gradient, doubling the learning rate doubles the distance the parameters move.

# Minibatches

A minibatch is a small group of training examples processed together. A common training loop averages their losses and uses the resulting gradient for one update.

# Epochs

One epoch covers the training set once. For a fixed collection of examples, training for three epochs gives the model three passes over that collection.

# Language models

A language model assigns probabilities to token sequences. An autoregressive model does this by predicting the next token after each prefix.

# GPT

GPT stands for Generative Pre-trained Transformer. This family of models first learns to predict tokens from text and can later receive additional training for a particular task.

# Tokens

A token is a unit of text processed by a language model. A tokenizer might assign a single token to a word or a punctuation mark, or split one word into several tokens.

# Tokenizers

A tokenizer splits text into tokens and looks up their integer IDs. The same mapping lets a decoder turn a sequence of token IDs back into text.

# Vocabulary

The vocabulary is the collection of tokens the model recognizes. Each vocabulary entry has an ID that identifies its row in the embedding table.

# Embeddings

An embedding table contains a learned vector for each token ID. Looking up an ID retrieves its vector, which becomes part of the input to the first transformer block.

# Position information

Moving a word can change a sentence's meaning. Positional encodings supply information about where tokens occur so a transformer can use their order.

# Transformers

A transformer processes a sequence through a stack of blocks. Attention mixes information across positions, and a feedforward layer transforms each position's vector separately.

# Self-attention

Self-attention updates each position using a weighted combination of value vectors from the same sequence. A position can draw information from other positions that its attention mask permits.

# Queries and keys

A query describes what the current position needs. Attention compares that query with the keys at available positions to score how much each position might contribute.

# Values

Each position supplies a value vector containing information it can contribute. An attention head multiplies these vectors by their attention weights and adds the results.

# Causal masking

During training, the entire sequence may already be in memory. A causal mask prevents a decoder position from attending to future tokens that would reveal its prediction target.

# Attention heads

Multi-head attention runs several attention calculations in parallel. Each head has its own projections, so different heads can learn different relationships between the same tokens.

# Feedforward layers

A transformer's feedforward network applies the same learned function independently to every position. A nonlinear activation between two linear layers lets it represent more complex transformations.

# Residual connections

A residual connection adds a block's input to the output of a transformation. This gives information and gradients a direct route around that transformation.

# Logits

The output layer of a language model produces a raw score for each possible next token. These scores are called logits and can be positive or negative.

# Softmax

Softmax converts logits into probabilities. It exponentiates each logit and divides the result by the sum of all the exponentials, making the probabilities sum to one.

# Cross-entropy

For a single known target token, cross-entropy loss equals the negative natural logarithm of the predicted probability of that token. More probability on the target gives a lower loss.

# Context window

The context window limits how many tokens the model can consider in one pass. A sliding window keeps the most recent tokens and discards older ones as the sequence grows.

# Generation

To generate text, a decoder predicts the next token, chooses one and appends it to the input. It repeats these steps until a stop token or a length limit ends generation.

# Greedy decoding

Greedy decoding picks the token with the highest score at each step. A locally best choice can lead to a sequence with a lower overall probability than another sequence.

# Temperature

Temperature controls how sharply token scores affect sampling. Dividing logits by a smaller positive temperature concentrates probability on higher scores, while a larger temperature makes the distribution flatter.

# Fine-tuning

Fine-tuning continues training from existing model weights. To teach question answering, one approach shows the model a question and trains it to predict the answer tokens.
