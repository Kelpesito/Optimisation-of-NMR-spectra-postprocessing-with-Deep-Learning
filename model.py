import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.models import Model, clone_model
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, \
    Activation, MaxPooling1D, Conv1DTranspose, Concatenate, Dropout, Add,\
    Multiply
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from losses import *


def conv_block(x, kernels, kernel_size, Lambda):
    """
    Builds a convolutional block formed by:
    Conv1D -> BatchNormalization -> ReLU -> Conv1D -> BatchNormalization ->
    ReLU
    ----------
    Parameters:
    -----------
    x: Tensor
        Input tensor for the convolutional block
    kernels: int
        Number of kernels for each convolutional layer
    kernel_size: int
        Size of the convolutional kernels
    lambda: float
        L2 Regularization coefficient
    ------------
    Returns:
    --------
    Tensor
        Output tensor after passing through the convolutional block
    """

    x = Conv1D(kernels, kernel_size, padding="same",
               kernel_initializer="he_normal",
               kernel_regularizer=l2(Lambda))(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv1D(kernels, kernel_size, padding="same",
               kernel_initializer="he_normal",
               kernel_regularizer=l2(Lambda))(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    return x


def unet(input_size, depth, kernel_size, Lambda):
    """
    Builds a 1D U-Net model.
    ----------
    Parameters:
    -----------
    input_size : tuple
        Shape of the input tensor (length, channels).
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D U-Net architecture.
    """

    inputs = Input(input_size)

    # Encoder
    x = inputs
    encoder_blocks = []
    kernels = 64
    for i in range(depth):
        x = conv_block(x, kernels, kernel_size, Lambda)
        encoder_blocks.append(x)
        x = MaxPooling1D(pool_size=2)(x)
        kernels *= 2

    # Bottleneck
    x = conv_block(x, kernels, kernel_size, Lambda)
    x = Dropout(0.2)(x)

    # Decoder
    for i in reversed(range(depth)):
        kernels //= 2
        x = Conv1DTranspose(kernels, kernel_size=2, strides=2,
                            padding="same")(x)
        x = Concatenate()([encoder_blocks[i], x])
        x = conv_block(x, kernels, kernel_size, Lambda)

    # Output layer
    outputs = Conv1D(1, kernel_size=1, activation="linear")(x)

    
    return Model(inputs=inputs, outputs=outputs) 


def unet_comp(depth, kernel_size, lr, loss, Lambda, input_size=(800,1)):
    """
    Builds and compiles a 1D U-Net model.
    ----------
    Parameters:
    -----------
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the 1D U-Net architecture.
    """

    possible_losses = {"MAE": MAE, "SSIM_loss": SSIM_loss, "RMSE": RMSE,
                       "nMAE": nMAE}

    model = unet(input_size, depth, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss=possible_losses[loss],
                  metrics=[MAE, nMAE, SSIM, RMSE, relative_SAR])
    return model


def model_builder(hp):
    """
    Builds and compiles a 1D U-Net hyper-model.
    ----------
    Parameters:
    -----------
    hp: Hyperparemeters
        List of hyperparameters to be tested:
            - kernel size: [3, 5, 11]
            - depth: [3, 4, 5]
            - lr: [1e-2, 1e-3, 1e-4, 1e-5]
            - loss: ["MAE", "SSIM_loss"]
            - Lambda: [1e-2, 1e-3, 1e-4]
    -----------
    Returns:
    --------
    Hypermodel
        Hypermodel with the search space of hyperparameters
    """

    kernel_size = hp.Choice("kernel_size", values=[3, 5, 11])
    depth = hp.Choice("depth", values=[3, 4, 5])
    lr = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4, 1e-5])
    loss = hp.Choice("loss",
                     values=["MAE", "nMAE", "SSIM_loss"])
    Lambda = hp.Choice("lambda", values=[1e-2, 1e-3, 1e-4])
    model = unet_comp(depth, kernel_size, lr, loss, Lambda)
    return model


def serial_unet(input_size, depths, kernel_size, Lambda):
    """
    Builds an in-series-1D-U-Net model.
    ----------
    Parameters:
    -----------
    input_size: tuple
        Shape of the input tensor (length, channels).
    depths: list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size: int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D U-Net architecture.
    """

    inputs = Input(input_size)
    input = inputs
    outs = []
    for i in range(len(depths)):
        out = unet(input_size, depths[i], kernel_size, Lambda)(input)
        outs.append(out)
        input = out
    
    combined_output = tf.stack(outs, axis=1)

    return Model(inputs=inputs, outputs=combined_output)


def serial_unet_comp(depths, kernel_size, lr, loss, Lambda,
                     input_size=(800,1), alpha=None, beta=None):
    """
    Builds and compiles an in-series-1D-U-Net model.
    ----------
    Parameters:
    -----------
    depths : list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    alpha: float
        Parameter 1 of the loss function.
        By default = None
    beta: float
        Parameter 2 of the loss function
        By default = None
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the in-series-1D-U-Net
        architecture.
    """
     
    possible_losses = {"MAE_2": MAE_2, "MAE_3": MAE_3,
                       "SSIM_loss_2": SSIM_loss_2, "SSIM_loss_3": SSIM_loss_3,
                       "RMSE": RMSE, "RMSE_2": RMSE_2}
    n = len(depths)
    try:
        loss_function = possible_losses[loss]
        if n == 2:
            loss_function = loss_function(alpha)
        elif n == 3:
            loss_function = loss_function(alpha, beta)
    except:
        raise ValueError(f"Unknown loss function: {loss}")

    model = serial_unet(input_size, depths, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr), loss=loss_function,
                  metrics=[MAE_metric, SSIM_metric, RMSE_metric,
                           relative_SAR_metric])
    return model


def model_builder_2(hp):
    """
    Builds and compiles a 2-in-series-1D U-Net hyper-model.
    ----------
    Parameters:
    -----------
    hp: Hyperparemeters
        List of hyperparameters to be tested:
            - kernel size: [3, 5, 11]
            - depth_1: [3, 4, 5]
            - depth_2: [3, 4, 5]
            - lr: [1e-2, 1e-3, 1e-4, 1e-5]
            - loss: ["MAE", "SSIM_loss"]
            - Lambda: [1e-2, 1e-3, 1e-4]
            - alpha: [0.25, 0.5, 0.75]
    -----------
    Returns:
    --------
    Hypermodel
        Hypermodel with the search space of hyperparameters
    """

    kernel_size = hp.Choice("kernel_size", values=[3, 5, 11])
    depth_1 = hp.Choice("depth_1", values=[3, 4, 5])
    depth_2 = hp.Choice("depth_2", values=[3, 4, 5])
    lr = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4, 1e-5])
    loss = hp.Choice("loss",
                     values=["MAE_2", "SSIM_loss_2"])
    Lambda = hp.Choice("lambda", values=[1e-2, 1e-3, 1e-4])
    alpha = hp.Choice("alpha", values=[0.25, 0.5, 0.75])
    model = serial_unet_comp([depth_1, depth_2], kernel_size, lr, loss,
                             Lambda, alpha=alpha)
    return model

def model_builder_3(hp):
    """
    Builds and compiles a 2-in-series-1D U-Net hyper-model.
    ----------
    Parameters:
    -----------
    hp: Hyperparemeters
        List of hyperparameters to be tested:
            - kernel size: [3, 5, 11]
            - depth_1: [3, 4, 5]
            - depth_2: [3, 4, 5]
            - depth_3: [3, 4, 5]
            - lr: [1e-2, 1e-3, 1e-4, 1e-5]
            - loss: ["MAE", "SSIM_loss"]
            - Lambda: [1e-2, 1e-3, 1e-4]
            - alpha: [0.25, 0.5, 0.75]
            - beta: [0.25, 0.5, 0.75]
    -----------
    Returns:
    --------
    Hypermodel
        Hypermodel with the search space of hyperparameters
    """

    kernel_size = hp.Choice("kernel_size", values=[3, 5, 11])
    depth_1 = hp.Choice("depth_1", values=[3, 4, 5])
    depth_2 = hp.Choice("depth_2", values=[3, 4, 5])
    depth_3 = hp.Choice("depth_3", values=[3, 4, 5])
    lr = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4])
    loss = hp.Choice("loss",
                     values=["MAE_3"])
    Lambda = hp.Choice("lambda", values=[1e-2, 1e-3, 1e-4])
    alpha = hp.Choice("alpha", values=[0.15, 0.5, 0.85])
    beta = hp.Choice("beta", values=[0.25, 0.5, 0.75])
    model = serial_unet_comp([depth_1, depth_2, depth_3], kernel_size, lr,
                             loss, Lambda, alpha=alpha, beta=beta)
    return model


def res_block(x, kernels, kernel_size, Lambda):
    """
    Builds a residual block formed by:
    ReLU(conv_block + BatchNorm(Conv1D))
    ----------
    Parameters:
    -----------
    x: Tensor
        Input tensor for the residual block
    kernels: int
        Number of kernels for each convolutional layer
    kernel_size: int
        Size of the convolutional kernels
    lambda: float
        L2 Regularization coefficient
    ------------
    Returns:
    --------
    Tensor
        Output tensor after passing through the residual block
    """

    x1 = conv_block(x, kernels, kernel_size, Lambda)
    x2 = Conv1D(kernels, 1, padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=l2(Lambda))(x)
    x2 = BatchNormalization()(x2)
    x = Add()([x1, x2])
    x = Activation("relu")(x)

    return x


def res_unet(input_size, depth, kernel_size, Lambda):
    """
    Builds a 1D Res-U-Net model.
    ----------
    Parameters:
    -----------
    input_size : tuple
        Shape of the input tensor (length, channels).
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Res-U-Net architecture.
    """

    inputs = Input(input_size)

    # Encoder
    x = inputs
    encoder_blocks = []
    kernels = 64
    for i in range(depth):
        x = res_block(x, kernels, kernel_size, Lambda)
        encoder_blocks.append(x)
        x = MaxPooling1D(pool_size=2)(x)
        kernels *= 2
    
    # Bottleneck
    x = res_block(x, kernels, kernel_size, Lambda)
    x = Dropout(0.2)(x)

    # Decoder
    for i in reversed(range(depth)):
        kernels //= 2
        x = Conv1DTranspose(kernels, kernel_size=2, strides=2,
                            padding="same")(x)
        x = Concatenate()([encoder_blocks[i], x])
        x = res_block(x, kernels, kernel_size, Lambda)
    
    # Output layer
    outputs = Conv1D(1, kernel_size=1, activation="linear")(x)

    return Model(inputs=inputs, outputs=outputs)


def res_unet_comp(depth, kernel_size, lr, loss, Lambda, input_size=(800,1)):
    """
    Builds and compiles a 1D Res-U-Net model.
    ----------
    Parameters:
    -----------
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the 1D Res-U-Net architecture.
    """

    possible_losses = {"MAE": MAE, "SSIM_loss": SSIM_loss, "RMSE": RMSE}

    model = res_unet(input_size, depth, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss=possible_losses[loss],
                  metrics=[MAE, SSIM, RMSE, relative_SAR])
    return model

def serial_res_unet(input_size, depths, kernel_size, Lambda):
    """
    Builds an in-series-1D-Res-U-Net model.
    ----------
    Parameters:
    -----------
    input_size: tuple
        Shape of the input tensor (length, channels).
    depths: list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size: int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Res-U-Net architecture.
    """

    inputs = Input(input_size)
    input = inputs
    outs = []
    for i in range(len(depths)):
        out = res_unet(input_size, depths[i], kernel_size, Lambda)(input)
        outs.append(out)
        input = out
    
    combined_output = tf.stack(outs, axis=1)

    return Model(inputs=inputs, outputs=combined_output)


def serial_res_unet_comp(depths, kernel_size, lr, loss, Lambda,
                         input_size=(800,1), alpha=None, beta=None):
    """
    Builds and compiles an in-series-1D-Res-U-Net model.
    ----------
    Parameters:
    -----------
    depths : list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    alpha: float
        Parameter 1 of the loss function.
        By default = None
    beta: float
        Parameter 2 of the loss function
        By default = None
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the in-series-1D-U-Net
        architecture.
    """
     
    possible_losses = {"MAE_2": MAE_2, "MAE_3": MAE_3,
                       "SSIM_loss_2": SSIM_loss_2, "SSIM_loss_3": SSIM_loss_3,
                       "RMSE": RMSE, "RMSE_2": RMSE_2}
    n = len(depths)
    try:
        loss_function = possible_losses[loss]
        if n == 2:
            loss_function = loss_function(alpha)
        elif n == 3:
            loss_function = loss_function(alpha, beta)
    except:
        raise ValueError(f"Unknown loss function: {loss}")

    model = serial_res_unet(input_size, depths, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr), loss=loss_function,
                  metrics=[MAE_metric, SSIM_metric, RMSE_metric,
                           relative_SAR_metric])
    return model


def attention_gate(xl, g, kernels, Lambda):
    """
    Builds an attention gate formed by:
    xl_hat = alpha * xl
    alpha = sigmoid(BatchNorm(Conv1D(ReLU(BatchNorm(Conv1D(g)) 
                                     + BatchNorm(Conv1D(xl)))))) 
    ----------
    Parameters:
    -----------
    xl: Tensor
        First input tensor for the attention gate
    g: Tensor
        Second input for the attention gate
    kernels: int
        Number of kernels for each convolutional layer
    lambda: float
        L2 Regularization coefficient
    ------------
    Returns:
    --------
    Tensor
        Output tensor after passing through the attention gate
    """

    F_int = kernels // 2

    x1 = Conv1D(F_int, kernel_size=1, padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=l2(Lambda))(xl)
    x1 = BatchNormalization()(x1)
    x2 = Conv1D(F_int, kernel_size=1, padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=l2(Lambda))(g)
    x2 = BatchNormalization()(x2)

    x = Add()([x1, x2])
    x = Activation("relu")(x)

    x = Conv1D(1, kernel_size=1, padding="same",
               kernel_initializer="he_normal",
               kernel_regularizer=l2(Lambda))(x)
    x = BatchNormalization()(x)
    
    alpha = Activation("sigmoid")(x)

    xl_hat = Multiply()([alpha, xl])

    return xl_hat


def attention_unet(input_size, depth, kernel_size, Lambda):
    """
    Builds a 1D Attention-U-Net model.
    ----------
    Parameters:
    -----------
    input_size : tuple
        Shape of the input tensor (length, channels).
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Attention-U-Net architecture.
    """

    inputs = Input(input_size)

    # Encoder
    x = inputs
    encoder_blocks = []
    kernels = 64
    for i in range(depth):
        x = conv_block(x, kernels, kernel_size, Lambda)
        encoder_blocks.append(x)
        x = MaxPooling1D(pool_size=2)(x)
        kernels *= 2
    
    # Bottleneck
    x = conv_block(x, kernels, kernel_size, Lambda)
    x = Dropout(0.2)(x)

    # Decoder
    for i in reversed(range(depth)):
        kernels //= 2
        g = Conv1DTranspose(kernels, kernel_size=2, strides=2,
                            padding="same")(x)
        x = attention_gate(encoder_blocks[i], g, kernels, Lambda)
        x = Concatenate()([x, g])
        x = conv_block(x, kernels, kernel_size, Lambda)
    
    # Output layer
    outputs = Conv1D(1, kernel_size=1, activation="linear")(x)

    return Model(inputs=inputs, outputs=outputs)


def attention_unet_comp(depth, kernel_size, lr, loss, Lambda,
                        input_size=(800,1)):
    """
    Builds and compiles a 1D Attention-U-Net model.
    ----------
    Parameters:
    -----------
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the 1D Attention-U-Net architecture.
    """

    possible_losses = {"MAE": MAE, "SSIM_loss": SSIM_loss, "RMSE": RMSE}

    model = attention_unet(input_size, depth, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss=possible_losses[loss],
                  metrics=[MAE, SSIM, RMSE, relative_SAR])
    
    return model

def serial_attention_unet(input_size, depths, kernel_size, Lambda):
    """
    Builds an in-series-1D-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    input_size: tuple
        Shape of the input tensor (length, channels).
    depths: list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size: int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Attention-U-Net architecture.
    """

    inputs = Input(input_size)
    input = inputs
    outs = []
    for i in range(len(depths)):
        out = attention_unet(input_size, depths[i], kernel_size, Lambda)(input)
        outs.append(out)
        input = out
    
    combined_output = tf.stack(outs, axis=1)

    return Model(inputs=inputs, outputs=combined_output)


def serial_attention_unet_comp(depths, kernel_size, lr, loss, Lambda,
                               input_size=(800,1), alpha=None, beta=None):
    """
    Builds and compiles an in-series-1D-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    depths : list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    alpha: float
        Parameter 1 of the loss function.
        By default = None
    beta: float
        Parameter 2 of the loss function
        By default = None
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the in-series-1D-U-Net
        architecture.
    """
     
    possible_losses = {"MAE_2": MAE_2, "MAE_3": MAE_3,
                       "SSIM_loss_2": SSIM_loss_2, "SSIM_loss_3": SSIM_loss_3,
                       "RMSE": RMSE, "RMSE_2": RMSE_2}
    n = len(depths)
    try:
        loss_function = possible_losses[loss]
        if n == 2:
            loss_function = loss_function(alpha)
        elif n == 3:
            loss_function = loss_function(alpha, beta)
    except:
        raise ValueError(f"Unknown loss function: {loss}")

    model = serial_attention_unet(input_size, depths, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr), loss=loss_function,
                  metrics=[MAE_metric, SSIM_metric, RMSE_metric,
                           relative_SAR_metric])
    return model


def res_attention_unet(input_size, depth, kernel_size, Lambda):
    """
    Builds a 1D Res-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    input_size : tuple
        Shape of the input tensor (length, channels).
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Res-Attention-U-Net architecture.
    """

    inputs = Input(input_size)

    # Encoder
    x = inputs
    encoder_blocks = []
    kernels = 64
    for i in range(depth):
        x = res_block(x, kernels, kernel_size, Lambda)
        encoder_blocks.append(x)
        x = MaxPooling1D(pool_size=2)(x)
        kernels *= 2
    
    # Bottleneck
    x = res_block(x, kernels, kernel_size, Lambda)
    x = Dropout(0.2)(x)

    # Decoder
    for i in reversed(range(depth)):
        kernels //= 2
        g = Conv1DTranspose(kernels, kernel_size=2, strides=2,
                            padding="same")(x)
        x = attention_gate(encoder_blocks[i], g, kernels, Lambda)
        x = Concatenate()([x, g])
        x = res_block(x, kernels, kernel_size, Lambda)
    
    # Output layer
    outputs = Conv1D(1, kernel_size=1, activation="linear")(x)

    return Model(inputs=inputs, outputs=outputs)


def res_attention_unet_comp(depth, kernel_size, lr, loss, Lambda,
                            input_size=(800,1)):
    """
    Builds and compiles a 1D Res-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    depth : int
        Number of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the 1D Res-Attention-U-Net
        architecture.
    """

    possible_losses = {"MAE": MAE, "SSIM_loss": SSIM_loss, "RMSE": RMSE, "nMAE": nMAE}

    model = res_attention_unet(input_size, depth, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss=possible_losses[loss],
                  metrics=[MAE, SSIM, RMSE, relative_SAR])

    return model


def serial_res_attention_unet(input_size, depths, kernel_size, Lambda):
    """
    Builds an in-series-1D-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    input_size: tuple
        Shape of the input tensor (length, channels).
    depths: list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size: int
        Size of the convolutional kernels.
    Lambda: float
        L2 Regularization coefficient.
    -----------
    Returns:
    --------
    Model
        A Keras Model implementing the 1D Attention-U-Net architecture.
    """

    inputs = Input(input_size)
    input = inputs
    outs = []
    for i in range(len(depths)):
        out = res_attention_unet(input_size, depths[i], kernel_size, Lambda)(
            input)
        outs.append(out)
        input = out
    
    combined_output = tf.stack(outs, axis=1)

    return Model(inputs=inputs, outputs=combined_output)


def serial_res_attention_unet_comp(depths, kernel_size, lr, loss, Lambda,
                                   input_size=(800,1), alpha=None, beta=None):
    """
    Builds and compiles an in-series-1D-Attention-U-Net model.
    ----------
    Parameters:
    -----------
    depths : list[int]
        List of numbers of downsampling and upsampling layers.
    kernel_size : int
        Size of the convolutional kernels.
    lr: float
        Learning rate
    loss: str
        Loss function
    lambda: float
        L2 Regularization coefficient
    input_size : tuple
        Shape of the input tensor (length, channels).
        By default = (800,1)
    alpha: float
        Parameter 1 of the loss function.
        By default = None
    beta: float
        Parameter 2 of the loss function
        By default = None
    -----------
    Returns:
    --------
    Model
        A compiled Keras Model implementing the in-series-1D-U-Net
        architecture.
    """
     
    possible_losses = {"MAE_2": MAE_2, "MAE_3": MAE_3,
                       "SSIM_loss_2": SSIM_loss_2, "SSIM_loss_3": SSIM_loss_3,
                       "RMSE": RMSE, "RMSE_2": RMSE_2,
                       "nMAE_2": nMAE_2}
    n = len(depths)
    try:
        loss_function = possible_losses[loss]
        if n == 2:
            loss_function = loss_function(alpha)
        elif n == 3:
            loss_function = loss_function(alpha, beta)
    except:
        raise ValueError(f"Unknown loss function: {loss}")

    model = serial_res_attention_unet(input_size, depths, kernel_size, Lambda)
    model.compile(optimizer=Adam(learning_rate=lr), loss=loss_function,
                  metrics=[MAE_metric, SSIM_metric, RMSE_metric,
                           relative_SAR_metric])
    return model


def model_builder_residual_attention(hp):
    """
    Builds and compiles a 1D U-Net hyper-model.
    ----------
    Parameters:
    -----------
    hp: Hyperparemeters
        List of hyperparameters to be tested:
            - kernel size: [3, 5, 11]
            - depth: [3, 4, 5]
            - lr: [1e-2, 1e-3, 1e-4, 1e-5]
            - loss: ["MAE", "SSIM_loss"]
            - Lambda: [1e-2, 1e-3, 1e-4]
    -----------
    Returns:
    --------
    Hypermodel
        Hypermodel with the search space of hyperparameters
    """

    kernel_size = hp.Choice("kernel_size", values=[3, 5, 11])
    depth = hp.Choice("depth", values=[3, 4, 5])
    lr = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4, 1e-5])
    loss = hp.Choice("loss",
                     values=["MAE", "nMAE", "SSIM_loss"])
    Lambda = hp.Choice("lambda", values=[1e-2, 1e-3, 1e-4])
    model = res_attention_unet_comp(depth, kernel_size, lr, loss, Lambda)
    return model


def model_builder_residual_attention_2(hp):
    """
    Builds and compiles a 2-in-series-1D U-Net hyper-model.
    ----------
    Parameters:
    -----------
    hp: Hyperparemeters
        List of hyperparameters to be tested:
            - kernel size: [3, 5, 11]
            - depth_1: [3, 4, 5]
            - depth_2: [3, 4, 5]
            - lr: [1e-2, 1e-3, 1e-4, 1e-5]
            - loss: ["MAE", "SSIM_loss"]
            - Lambda: [1e-2, 1e-3, 1e-4]
            - alpha: [0.25, 0.5, 0.75]
    -----------
    Returns:
    --------
    Hypermodel
        Hypermodel with the search space of hyperparameters
    """

    kernel_size = hp.Choice("kernel_size", values=[3, 5, 11])
    depth_1 = hp.Choice("depth_1", values=[3, 4, 5])
    depth_2 = hp.Choice("depth_2", values=[3, 4, 5])
    lr = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4, 1e-5])
    loss = hp.Choice("loss",
                     values=["MAE_2", "nMAE_2", "SSIM_loss_2"])
    Lambda = hp.Choice("lambda", values=[1e-2, 1e-3, 1e-4])
    alpha = hp.Choice("alpha", values=[0.25, 0.5, 0.75])
    model = serial_res_attention_unet_comp([depth_1, depth_2], kernel_size,
                                           lr, loss, Lambda, alpha=alpha)
    return model


def combine_models(model1, model2):

    model1 = clone_model(model1)
    model1.set_weights(model1.get_weights())
    model1._name = "model1"

    model2 = clone_model(model2)
    model2.set_weights(model2.get_weights())
    model2._name = "model2"

    input_layer = Input(shape=model1.input_shape[1:])
    x = model1(input_layer)
    output_layer = model2(x)
    combined_model = Model(inputs=input_layer, outputs=output_layer)

    return combined_model
