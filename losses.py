import tensorflow as tf
import numpy as np
from scipy.integrate import simpson

def MAE(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def MAE_2(alpha):
    def loss(y_true, y_pred):
        return alpha*MAE(y_true[:,0,:], y_pred[:,0,:]) + (1-alpha)*MAE(y_true[:,1,:], y_pred[:,1,:])
    return loss


def MAE_3(alpha, beta):
    def loss(y_true, y_pred):
        weights = tf.nn.softmax([alpha, beta, 1-alpha-beta])
        return weights[0]*MAE(y_true[:,0,:], y_pred[:,0,:]) + weights[1]*MAE(y_true[:,1,:], y_pred[:,1,:]) + weights[2]*MAE(y_true[:,2,:], y_pred[:,2,:])
    return loss

def MAE_metric(y_true, y_pred):
    return MAE(y_true[:,-1,:], y_pred[:,-1,:])


def nMAE(y_true, y_pred):
    return MAE(y_true, y_pred) / (tf.reduce_max(y_true) - tf.reduce_min(y_true))


def nMAE_2(alpha):
    def loss(y_true, y_pred):
        return alpha*nMAE(y_true[:,0,:], y_pred[:,0,:]) + (1-alpha)*nMAE(y_true[:,1,:], y_pred[:,1,:])
    return loss


def nMAE_3(alpha, beta):
    def loss(y_true, y_pred):
        weights = tf.nn.softmax([alpha, beta, 1-alpha-beta])
        return weights[0]*nMAE(y_true[:,0,:], y_pred[:,0,:]) + weights[1]*nMAE(y_true[:,1,:], y_pred[:,1,:]) + weights[2]*nMAE(y_true[:,2,:], y_pred[:,2,:])
    return loss

def nMAE_metric(y_true, y_pred):
    return nMAE(y_true[:,-1,:], y_pred[:,-1,:])


def MAE_integral_penalty(gamma):
    def loss(y_true, y_pred):
        return MAE(y_true, y_pred) + gamma*abs(tf.reduce_sum(y_true - y_pred))
    return loss

def weighted_MAE(gamma):
    def loss(y_true, y_pred):
        weights = 1 + gamma * tf.abs(y_true)
        return tf.reduce_mean(weights * tf.abs(y_true - y_pred))
    return loss

def RMSE(y_true, y_pred):
    return tf.math.sqrt(tf.reduce_mean((y_pred - y_true)**2))

def RMSE_2(alpha):
    def loss(y_true, y_pred):
        return alpha*RMSE(y_true[:,0,:], y_pred[:,0,:]) + (1-alpha)*RMSE(y_true[:,1,:], y_pred[:,1,:])
    return loss

def RMSE_metric(y_true, y_pred):
    return RMSE(y_true[:,-1,:], y_pred[:,-1,:])


def SSIM(y_true, y_pred, k1=0.01, k2=0.03):
    L = tf.maximum(tf.reduce_max(y_true), tf.reduce_max(y_pred))  # Max size of signal
    # Stability constants
    c1 = (k1 * L) ** 2
    c2 = (k2 * L) ** 2
    
    mu_x = tf.reduce_mean(y_true)
    mu_y = tf.reduce_mean(y_pred)
    sigma_x = tf.math.reduce_std(y_true)
    sigma_y = tf.math.reduce_std(y_pred)
    sigma_xy = tf.reduce_mean(y_true*y_pred) - mu_x * mu_y

    # SSIM
    ssim_score = ((2*mu_x*mu_y + c1)*(2*sigma_xy + c2))/((mu_x**2 + mu_y**2 + c1)*(sigma_x**2 + sigma_y**2 + c2))

    return tf.reduce_mean(ssim_score)


def SSIM_metric(y_true, y_pred):
    return SSIM(y_true[:,-1,:], y_pred[:,-1,:])


def SSIM_loss(y_true, y_pred):
    return 1 - SSIM(y_true, y_pred)


def SSIM_loss_2(alpha):
    def loss(y_true, y_pred):
        return alpha*SSIM_loss(y_true[:,0,:], y_pred[:,0,:]) + (1-alpha)*SSIM_loss(y_true[:,1,:], y_pred[:,1,:])
    return loss


def SSIM_loss_3(alpha, beta):
    def loss(y_true, y_pred):
        weights = tf.nn.softmax([alpha, beta, 1-alpha-beta])
        return weights[0]*SSIM_loss(y_true[:,0,:], y_pred[:,0,:]) + weights[1]*SSIM_loss(y_true[:,1,:], y_pred[:,1,:]) + weights[2]*SSIM_loss(y_true[:,2,:], y_pred[:,2,:])
    return loss


def relative_SAR(y_true, y_pred, epsilon=1e-7):
    P_true = tf.reduce_mean(y_true**2)
    P_alter = tf.reduce_mean((y_true - y_pred)**2)

    SAR = 10*tf.math.log(P_true/(P_alter + epsilon))/tf.math.log(10.)
    
    return SAR


def relative_SAR_metric(y_true, y_pred):
    return relative_SAR(y_true[:,-1,:], y_pred[:,1,:])


def cross_corr(y_true, y_pred):
    corr = np.correlate(y_true, y_pred, mode='full')
    E_true = np.sum(y_true**2)
    E_pred = np.sum(y_pred**2)
    
    corr_norm = corr / np.sqrt(E_true * E_pred)
    
    return np.max(corr_norm)

def int_dif_error(y_true, y_pred):
    f = np.linspace(-40, 40, 800)
    int_y_true = simpson(y_true - np.min(y_true), f)
    int_y_pred = simpson(y_pred - np.min(np.array([y_pred[0], y_pred[-1]])), f)
    
    return (int_y_pred - int_y_true) / int_y_true * 100
    