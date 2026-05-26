import os
import numpy as np
import pandas as pd
from osgeo import gdal
import joblib
import warnings
from scipy.ndimage import zoom
import math
warnings.filterwarnings("ignore")


## 开始读取模型和scaler

def write_img(filename, im_proj, im_geotrans, im_data):
    # 判断栅格数据的数据类型
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32
    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    else:
        im_bands, (im_height, im_width) = 1, im_data.shape
    # 创建文件
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)
    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)
    if im_bands == 1:
        dataset.GetRasterBand(1).WriteArray(im_data)
    else:
        for i in range(im_bands):
            dataset.GetRasterBand(i + 1).WriteArray(im_data[i])

    del dataset


def read_image(image_path):
    """定义图像加载函数"""

    # 打开TIFF文件
    dataset = gdal.Open(image_path, gdal.GA_ReadOnly)
    # 读取波段数据到数组
    image = dataset.ReadAsArray()

    # # 异常值处理
    # image[image < 0] = np.nan
    # image[image > 9999] = np.nan

    im_proj = dataset.GetProjection()
    im_geotrans = dataset.GetGeoTransform()

    # 关闭数据集
    dataset = None

    return image, im_proj, im_geotrans


def cz_arr(_original_array, _target_shape):

    _original_shape = (_original_array.shape[0], _original_array.shape[1])

    # 计算缩放比例
    zoom_factors = np.array(_target_shape) / np.array(_original_shape)

    # 使用scipy.ndimage.zoom进行插值
    resized_array = zoom(_original_array, zoom_factors, order=0)

    return resized_array


# if __name__ == '__main__':
def xgboost_predict_s(model_path, data_path, out_path, feature_name, ii):
    # model_path = r"E:/xianyu_work/PH_sklearn/xgboost_model/"
    # data_path = r"F:/daan/"
    # out_path = r"F:/xgboost/out/"
    # feature_name = ['slope','SI3','SI2','SI1','SI','S5','S3','S2','NDWI','NDVI','CRSI','BI','cec']
    # data_out = r'SVM_predict.tif'

    data_out = f'{out_path}/xgboost_predict_{str(ii + 1).zfill(2)}.tif'
    ##
    model_n = f'model_{str(ii + 1).zfill(2)}.pkl'
    # scaler_n = f'scaler_{str(ii + 1).zfill(2)}.pkl'

    # scaler = joblib.load(model_path + scaler_n)
    model = joblib.load(model_path + model_n)

    # 获取总共多少像元
    feature_path = os.path.join(data_path, feature_name[1])
    feature_path = os.path.join(feature_path, feature_name[1] + '.dat')
    image, im_proj, im_geotrans = read_image(feature_path)
    h, w = image.shape[0], image.shape[1]
    win_nl = int(math.ceil(h/400))
    win_ns = int(math.ceil(w/400))
    result = np.zeros((h,w),dtype=np.float32)
    # for ii in range(12,13):
    #     for jj in range(12,13):
    for ii in range(win_nl):
        for jj in range(win_ns):
            feature_li = np.zeros((160000,len(feature_name)),dtype=np.float16)
            xx_indx1 = ii*400
            yy_indx1 = jj*400
            xx_indx2 = (ii+1)*400
            yy_indx2 = (jj+1)*400
            if xx_indx2>(h-1):
                xx_indx2 = h-1
                xx_indx1 = xx_indx2-400
            if yy_indx2>(w-1):
                yy_indx2 = w-1
                yy_indx1 = yy_indx2-400
            ## 分块读取

            for nn,feature in enumerate(feature_name):
                print(feature)
                feature_path = f'{data_path}/{feature}'
                feature_path = f'{feature_path}/{feature}.dat'
                # 读取图像
                target_shape = (400,400)
                image, _, _ = read_image(feature_path)
                image = image[xx_indx1:xx_indx2,yy_indx1:yy_indx2]
                if feature in ['cec', 'DEM', 'slope', 'JY']:
                    image = cz_arr(image, target_shape)
                    if feature == 'cec':
                        image = image / 100
                # 使用条件索引替换NaN为-1
                image[np.isnan(image)] = -1
                # 将数据变为float16
                image = image.astype(np.float16)
                # 使用条件索引将inf和-inf替换为-1
                image[np.isinf(image)] = -1
                # 给image进行reshape
                image = image.reshape(-1,1)
                feature_li[:,nn:nn+1] = image
                del image
            # 生成mask
            mask = feature_li[:,1].copy()
            # 生成特征值
            #feature_arr = np.array(feature_li)
            feature_arr = np.array(feature_li)
            del feature_li
            # 进行预测
            feature_arr_s = feature_arr
            # scaler.fit_transform(feature_arr)
            # feature_arr_s = scaler.transform(feature_arr)
            # 使用条件索引将inf和-inf替换为-1
            feature_arr_s[np.isinf(feature_arr_s)] = -1
            mask[feature_arr_s[:, 0] == -1] = -1
            del feature_arr
            y_pred = model.predict(feature_arr_s)
            y_pred[mask == -1] = -1
            del feature_arr_s
            del mask
            y_pred = y_pred.astype(np.float16)
            result[xx_indx1:xx_indx2,yy_indx1:yy_indx2] = y_pred.reshape(400,400)
            del y_pred
    write_img(data_out, im_proj, im_geotrans, result)
    print('DONE!')