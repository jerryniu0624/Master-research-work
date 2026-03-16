import numpy as np
import glob
import pathlib
from scipy.io import loadmat
import scipy.io as sio
import hdf5storage
import h5py
import openpyxl
import collections
#from utils import same_seeds
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import os

#设置随机种子
#same_seeds()

dir = r'F:\FSL_Benchmark\FSL_Benchmark'

#读取高光谱数据和标签
def read_raw_data(data_path, data_name):
    #path = pathlib.Path(f'./data_set/{data_path}/').absolute()
    path = dir + f'/data_set/{data_path}/'
    #print(path)
    #先保存为了.npy文件,在这里再读出来
    if data_name in ['Chikusei','Xiong_an','Houston']:
        temp_data = path + rf'{data_name}/{data_name}.mat'
        temp_gt = path + rf'{data_name}/{data_name}_gt.mat'
        #print(temp)
        data_dict = hdf5storage.loadmat(fr'{temp_data}')
        data_gt_dict = hdf5storage.loadmat(fr'{temp_gt}')
        #data_dict =  h5py.File(path / rf'{data_name}/{data_name}.mat')
        #data_gt_dict = h5py.File(path / rf'{data_name}/{data_name}_gt.mat')
        data_name = [t for t in list(data_dict.keys()) if not t.startswith('__')][0]
        data_gt_name = [t for t in list(data_gt_dict.keys()) if not t.startswith('__')][0]
        data = data_dict[data_name]
        data_gt = np.array(data_gt_dict[data_gt_name]).astype(np.int64)
          #D:\特征库项目\FSL_Benchmark\FSL_Benchmark\data_set\2_Dioni\Dioni\Dioni_gt
    else: #D:\特征库项目\FSL_Benchmark\FSL_Benchmark\data_set\2_Dioni\Dioni\Dioin_gt.mat
        print(path + rf'{data_name}/{data_name}.mat')
        data_dict = loadmat(path + rf'{data_name}/{data_name}.mat')

        data_gt_dict = loadmat(path + rf'{data_name}/{data_name}_gt.mat')
        data_name = [t for t in list(data_dict.keys()) if not t.startswith('__')][0]
        data_gt_name = [t for t in list(data_gt_dict.keys()) if not t.startswith('__')][0]
        data = data_dict[data_name]
        data_gt = data_gt_dict[data_gt_name].astype(np.int64)
    print(data.shape)
    print(data_gt.shape)
    return data, data_gt

#统计数据集的类别和样本信息。输入数据个gt，输出信息的相关表格
def info_check(data = None,gt = None,data_set_name='this'):
    width, height, channel = data.shape
    #print(data.shape,gt.shape)

    #画GT

    plt.imshow(gt)
    # 保存预测的map
    # 原文代码
    #plt.savefig("/SA_dfslsvm_" + str(np.sum(np.trace(matrix)) / float(n)) + "_" + str(INDEX + 1) + ".png", dpi=1000)  # 保存图像
    plt.show()

    classes_num = np.max(gt)+1
    # 2.调用Workbook()方法
    wb = openpyxl.Workbook()
    # 3. 新建一个excel文件，并且在单元表为"sheet1"的表中写入数据
    ws = wb.create_sheet()
    #表头
    ws.cell(1, 1).value = 'class_id'
    ws.cell(1, 2).value = 'num'
    for i in range(classes_num):
        #统计每个类别的数量
        sample_num = np.argwhere(gt==i).shape[0]
        print(f'第{i}个类别一共有{sample_num}个样本')
        #写入excel文件
        ws.cell(row=(i + 2), column=1).value = i
        ws.cell(row=(i + 2), column=2).value = sample_num

    # 5.保存表格
    wb.save(f'F:\高光谱图像_类别样本数量\{data_set_name}.xlsx')
    print('成功保存高光谱图像样本信息！')


#函数拟合(在后面补)。用来上采样
def Function_Fitting(data,threshold=100):
    width, height, channel = data.shape
    zero_data = np.zeros((width, height, threshold))
    # 将HSI图像填进去
    zero_data[:, :, :channel] = data
    for i in range(width):
        for j in range(height):
            y = data[i, j, :]
            x = np.arange(0, channel)
            # 拟合。使用三次多项式拟合
            params = np.polyfit(x, y, 3)
            # print('查看参数',params)
            # 根据得到的参数构建拟合得到的函数
            param_func = np.poly1d(params)
            # print('查看得到的拟合函数',param_func)
            # 根据函数得到的想要的值。输入余下的像素生成像素值
            x_ = np.arange(channel, threshold)
            y_ = param_func(x_)
            zero_data[i, j, channel:threshold] = y_
            #print('插入后的数据',y_)
    #print('插值后数据的形状', zero_data.shape)
    return zero_data

#实现波长范围统一。功能：根据波长范围选择波段。仅限制波长，不会限制波段数量
def unif_wave_legth(length,end_length,data):
    '''
    :param legth:  length scale of input data
    :param end_length: top bound of length that you want
    :param data: HSI data_set
    :return: processed data
    '''
    #print(length)
    width, height, channel = data.shape
    legth_scale_0 = length[1] - length[0]
    legth_scale_1 = end_length - length[0]
    X = int((legth_scale_1  / legth_scale_0) * data.shape[2])
    print('X',X)
    #courrent_data = np.zeros((width, height,X))
    #remain_data = np.zeros((width, height,channel-X))
    if X <= data.shape[2]:
    #波长在1000nm内的波段
        courrent_data = data[:,:,:X]
        #波长超出1000的数据
        remain_data = data[:,:,X:]
        print(f'当前数据集在{end_length}纳米波长范围内的波段数量',X)
    else:
        '''
       # 波长在1000nm内的波段
        courrent_data = Function_Fitting(data,X)
        print('shape od courrent_data',courrent_data.shape)
        # 波长超出1000的数据
        remain_data = data[:,:,:2]
        # = courrent_data[:,:,100:]
        print(f'当前数据集在{end_length}纳米波长范围内的波段数量', X)
        #'''
        courrent_data = data
        remain_data = data[:,:,:2]
    return courrent_data,remain_data #波长在1000nm之前和1000之后的数据

#主成分分析，用来降维
def PCA_transform_img(img=None, n_principle=100):

    height = img.shape[0]
    width = img.shape[1]
    dim = img.shape[2]   #channel
    # reshape img, HORIZONTALLY strench the img, without changing the spectral dim.
    reshaped_img = img.reshape(height * width, dim)
    #进行主成分分析
    pca = PCA(n_components=n_principle) # 保留下来的特征个数n
    pca_img = pca.fit_transform(reshaped_img) # 用reshaped_img来训练PCA模型，同时返回降维后的数据
                  # shape (n_samples, n_features)

    # Regularization: Think about energy of each principles here.
    reg_img = pca_img * 1.0 / pca_img.max()
    # print(reg_img.shape)  (207400, 3)
    reg_img = reg_img.reshape(height,width,-1)
    print('reg_img.shape',reg_img.shape)
    return reg_img

#均匀采样。用来降维
def uniform_sampling(data=None,threshold=100):
    width, height, channel = data.shape
    index = np.linspace(0, channel - 1, threshold).astype(np.int64)
    # print(index)
    data = data[:, :, index]
    return data



#三次样条插值(在中间插)。用来上采样
def interpolate_1d(data,threshold=100):
    width, height, channel = data.shape
    zero_data = np.zeros((width, height, threshold))

    for i in range(width):
        for j in range(height):
            y = data[i, j, :]
            x = np.linspace(0,1,num=channel)
            # 拟合
            #线性插值
            f1 = interp1d(x , y , kind='cubic')
            #三次多项式插值
            #f1 = interp1d(x , y , kind= 'cubic' )
            # print('查看参数',params)
            #均匀的取点
            x_pred = np.linspace(0, 1, threshold)
            #用拟合的函数求出对应的函数值
            y1=f1(x_pred)
            # print('查看得到的拟合函数',param_func)
            # 将HSI图像填进去
            zero_data[i, j,:] = y1
            #print('插入后的数据',y1)
    #print('插值后数据的形状',zero_data.shape)
    return zero_data





#实现波段数量统一。设置一个波段数量的阈值，小于阈值补齐，多于阈值的采样
def unif_channel_num(data,threshold):

    #根据路径读取数据
    print('查看数据形状', data.shape)
    width,height,channel = data.shape
    #print(width,height,channel)
    #判断波段数量,根据波段数量操作
    #波段数量大于阈值
    if channel >= threshold:
        #采用均匀采样降维
        #data = uniform_sampling(data, threshold)
        #print('波段数量对齐的方式为均匀采样')
        #采用PCA降维
        data = PCA_transform_img(data,threshold)
        print('波段数量对齐的方式为PCA')
    #波段数量小于阈值
    else:
        #在中间插值
        data = interpolate_1d(data,threshold)
        print('波段数量对齐的方式为插值')
        #在末尾补齐
        #data = Function_Fitting(data,threshold)
    print('查看数据形状',data.shape)
    return data

#切图块返回为一个图块的特征展平(1, 243) 243 = 9*9*3
def Patch(data,height_index,width_index,PATCH_SIZE):   # PATCH_SIZE为一个patch（边长-1）的一半    data维度(H,W,C)
    height_slice = slice(height_index-PATCH_SIZE, height_index+PATCH_SIZE+1)#slice(start,stop,step) 返回切片对象
    width_slice = slice(width_index-PATCH_SIZE, width_index+PATCH_SIZE+1)
    # 由height_index和width_index定位patch中心像素
    patch = data[height_slice, width_slice,:]
    patch_ = patch.reshape(-1,patch.shape[0]*patch.shape[1]*patch.shape[2])
    # print(patch.shape)                  #为一行  (1, 243) 243 = 9*9*3
    return patch,patch_ #第一个返回值为图块,用来产生base_data；第二个返回值将图块展平,用来novel_data

#查看同一个数据集的细粒度分类。通过话光谱曲线观察
def plot_curve_1(data,data_name,gt,class_id):
    '''
    :param data:
    :param data_name:
    :param class_id:
    :return:
    '''
    label_name = ['Grass Health','Grass Stressed','Grass Synthetic','Artificial turf',
                  'Evergreen trees','Deciduous trees','Bare earth','Water',
                  'Residential buildings', 'Sidewalks', 'Roads', 'Crosswalks',
                  'Major thoroughfares', 'Highways', 'Railways', 'Paved parking lots',
                  'Unpaved parking lots', 'Cars', 'Trains', 'Stadium seats',
]
    sample_num = 20
    for i,value in enumerate(class_id):
        sample = np.argwhere(gt == value)#[:sample_num]#求20个像素的平均光谱曲线
        np.random.shuffle(sample)
        sample = sample[:sample_num]
        #print('sample',sample)
        #print(data[sample].shape)
        sample_temp = np.zeros([sample_num,data.shape[2]])#(20,436)
        print(sample_temp.shape)
        for j in range(sample_num):
            sample_temp[j] = data[sample[j][0],sample[j][1],:]
        mean_curve = list(np.mean(sample_temp,axis=0))
        #print('mean_curve',mean_curve )
        plt.plot(range(len(mean_curve)),mean_curve,label=label_name[value-1])#label=str(value)
    plt.title(f'{data_name}')
    plt.xlabel('Band_num')
    plt.ylabel('Reflectance')
    #plt.legend(loc='upper left')
    plt.show()



#查看相同/不同类型传感器，相同类别的光谱曲线
def sensors_over_class(data,gt,dict,flag,class_id):
    '''

    :param data:
    :param gt:
    :param dict:   多重字典
    :param flag:  当前正在处理的数据集名称
    :param class_id: 传入当前数据集的正在处理的类别的id
    :return:
    '''

    sample_num = 20# 需要用多少个像素求平均
    mean_curve = None
    '''
    for i,key_1 in enumerate(dict):#每一个需要处理的类别
    #每一个需要处理的大类
    current_class = dict[key_1]#获得了一个字典
    
    for j,key_2 in enumerate(current_class):
    # #根据flag判断有没有需要处理的数据集
    if flag == key_2:
    
    current_id = current_class[key_2]#获得一个列表
    # #根据class_id 判断是否是否是需要处理的类别
    # 将当前类别的数据读出来，然后存档
    '''
    current_id = dict
    print(dict)
    for k, value in enumerate(current_id):
        print('Input class_id',value)
        if value == class_id:
            #读取并处理数据
            sample = np.argwhere(gt == value)[:sample_num]  # 求20个像素的平均光谱曲线
            #print('sample',sample)
            #print(data[sample].shape)
            sample_temp = np.zeros([sample_num, data.shape[2]])  # (20,436)
            print(sample_temp.shape)
            for j in range(sample_num):
                sample_temp[j] = data[sample[j][0], sample[j][1], :]
            mean_curve = list(np.mean(sample_temp, axis=0))
            print('mean_curve',mean_curve,value)
                            #保存数据
    return mean_curve

#解析保存的数据画图。相同数据集相同类别，不同数据集相同类别
def plot_curve_2(plot_data):
    '''

    :param plot_data: 一个多重字典
    :return:
    '''
    for i,key_1 in enumerate(plot_data):#每一个需要处理的大类。包含来自多个数据集的相同类别的光谱数据
        #每个大类画一张图
        temp_class = plot_data[key_1]# 获得大类的字典
        for j,key_2 in enumerate(temp_class):
            temp = temp_class[key_2]
            print(temp)
            for k in range(len(temp)):
                plt.plot(range(len(temp[k])), temp[k], label=str(key_2))
        plt.title(f'{key_1}')
        plt.xlabel('Band_num')
        plt.ylabel('Reflctance')
        plt.legend()
        plt.show()







######################################### 处理训练数据 #########################################################

# train_data_set = {'1_Washington_DC_Mall':'Washington_DC_Mall','4_Xiong_an':'Xiong_an','5_Xuzhou':'Xuzhou',
#             '7_WHU_Hi_HongHu':'WHU_Hi_HongHu','8_WHU_Hi_LongKou':'WHU_Hi_LongKou', '9_Shanghai':'Shanghai',
#                  '11_Botswana':'Botswana','12_Chikusei':'Chikusei','13_KSC':'KSC','14_Houston_2013':'Houston'
#                  ,'Salinas_corrected':'Salinas_corrected','PaviaU':'PaviaU','Pavia':'Pavia','Trento':'Trento',
#                  'MUUFL':'MUUFL','AeroRIT':'AeroRIT'} #
train_data_set = {'11_Botswana':'Botswana'  ,'12_Chikusei':'Chikusei','13_KSC':'KSC','14_Houston_2013':'Houston'
 ,'Salinas_corrected':'Salinas_corrected'}

                 #'3_Loukia':'Loukia','11_Botswana':'Botswana','12_Chikusei':'Chikusei','13_KSC':'KSC','14_Houston_2013':'Houston','2_Dioni':'Dioni','3_Loukia':'Loukia',
            #'14_Houston_2013':'Houston','15_Houston_2018':'Houston'}#'9_Shanghai':'Shanghai', '10_Hangzhou':'Hangzhou','2_Dioni':'Dioni','3_Loukia':'Loukia',,'15_Houston_2018':'Houston'
                                                        #,'9_Shanghai':'Shanghai','11_Botswana':'Botswana''13_KSC':'KSC',

#记录波长范围的字典。键为数据集的名字，键对应的列表中记录的是每个数据集数据的波长范围，单位为纳米
length_scale_train = {'1_Washington_DC_Mall':[400,2400],'4_Xiong_an':[400,1000],'5_Xuzhou':[415,2508],
            '7_WHU_Hi_HongHu':[400,1000],'8_WHU_Hi_LongKou':[400,1000],'9_Shanghai':[356,2577],
            '11_Botswana':[400,2500],'12_Chikusei':[363,1018],'13_KSC':[400,2500], '14_Houston_2013':[380,1050],
            'Salinas_corrected':[400,2500],'PaviaU':[430,860],'Pavia':[430,860],'Trento':[400,980],
            'MUUFL':[375,1050],'AeroRIT':[400,900]}
            #'14_Houston_2013':[380,1050],'15_Houston_2018':[380,1000]}#'9_Shanghai':[356,2577], '10_Hangzhou':[356,2577] #'2_Dioni':[400,2500],'3_Loukia':[400,2500],,'15_Houston_2018':[380,1050]
                                                                #,'9_Shanghai':[356,257 7],'11_Botswana':[400,2500],'13_KSC':[400,2500],
#与目标域类别相同的源域数据的类别(为了保证测试数据没有见过训练数据)
classes_same_with_target = {'1_Washington_DC_Mall':[3,5,6],'4_Xiong_an':[],'5_Xuzhou':[6],
            '7_WHU_Hi_HongHu':[1,2,22],'8_WHU_Hi_LongKou':[1,7],'9_Shanghai':[1],
            '11_Botswana':[1],'12_Chikusei':[1,8],'13_KSC':[13], '14_Houston_2013':[5,6,9],
            'Salinas_corrected':[],'PaviaU':[4,6],'Pavia':[1,2,3,4,5,6,7,8,9],'Trento':[4,6],
            'MUUFL':[1],'AeroRIT':[1,5]}#'3_Loukia':[13],'15_Houston_2018':[8],'9_Shanghai',:[1],'11_Botswana':[1],'13_KSC':[13],'''

#源域数据中有很多重复的类别，这有可能会影响模型训练，测试之前删除这些重复的类别，只保留一个
classes_same_in_source = {'1_Washington_DC_Mall':[5,6,7],'2_Dioni':[1,2,3,4,5,7,8,9,10,11,12,13,14],
                          '3_Loukia':[],
         '4_Xiong_an':[],'5_Xuzhou':[ ],'6_WHU_Hi_HanChuan':[9,14],
            '7_WHU_Hi_HongHu':[2],'8_WHU_Hi_LongKou':[2],'9_Shanghai':[1],'9_Shanghai':[2,3],'10_Hangzhou':[],
                          '11_Botswana':[1],'12_Chikusei':[],'13_KSC':[],
            '14_Houston_2013':[4,5,6],'15_Houston_2018':[1,2,3,9,11,14,15]} #,'15_Houston_2018':[1,2,3,9,11,14,15],'9_Shanghai':[1],'11_Botswana':[1],'13_KSC':[13],


#每个数据集中的近似类别
jinsi_same_dataset = {'15_Houston_2018':[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]}
'''{'1_Washington_DC_Mall':[],'2_Dioni':[],
                          '3_Loukia':[],
         '4_Xiong_an':[],'5_Xuzhou':[1,7,5,8 ],'6_WHU_Hi_HanChuan':[],
            '7_WHU_Hi_HongHu':[8,11,12,13],'8_WHU_Hi_LongKou':[],'9_Shanghai':[],'9_Shanghai':[],'10_Hangzhou':[],
                          '11_Botswana':[3,4],'12_Chikusei':[2,3],'13_KSC':[],
            '14_Houston_2013':[],'15_Houston_2018':[]}'''

#相同传感器，相同类别
same_sensor_same_class = {'Dense urban fabric':{'Dioni':[1],'Loukia':[1]},
                    'Water':{'Shanghai':[1],'Hangzhou':[1]},
                    'Cotton':{'WHU_Hi_HongHu':[4],'WHU_Hi_LongKou':[2]},
                          'Road': {'WHU_Hi_HanChuan': [14],'WHU_Hi_HongHu': [2]}}

#不同传感器，相同类别
diff_sensor_same_class = {'Grass':{'Washington_DC_Mall':[4],'Chikusei':[8]},
                    'Water':{'Shanghai':[1],'Hangzhou':[1],'Botswana':[1],'KSC':[13]},
                    'Rice':{'Xiong_an':[10],'Chikusei':[9]},
                          'Road': {'Washington_DC_Mall':[3],'WHU_Hi_HanChuan': [14],'WHU_Hi_HongHu': [2],'Houston':[9]}}



''''Dense urban fabric':{'Dioni':[1],'Loukia':[1]},
                    'Water':{'Shanghai':[1],'Hangzhou':[1]},
                    'Cotton':{'WHU_Hi_HongHu':[4],'WHU_Hi_LongKou':[2]},'''

#画相同、不同传感器相同类别的图
def plot_sensor_class(data_set,same_sensor_same_class):
    plot_data = {}
    data_names = []
    for key,value in enumerate(same_sensor_same_class.keys()):
        for key_,value_ in enumerate(same_sensor_same_class[value].keys()):
            data_names.append(value_)
        print('data_names',data_names)

    for index, key in enumerate(data_set.keys()):
        print(f'the {index + 1}_th data_set is processing ............................................')
        data_name = data_set[key]
        # print(key,data_set[key])
        if data_name in data_names:

            data_0, gt = read_raw_data(key, data_set[key])
            data_0 = (data_0 * 1.0 - data_0.min()) / (data_0.max() - data_0.min())
            print('max,min',data_0.max(),data_0.min())
            label_num = list(np.unique(gt))  # 最大为9，即除0外包括9类
            for j,index_1 in enumerate(label_num):#

                for i,key_1 in enumerate(same_sensor_same_class):
                    #获得需要处理的大类
                    same_class = same_sensor_same_class[key_1]
                    #获取所有大类类别(相同类别)
                    plot_data_keys = plot_data.keys()
                    # 如果不存在改键，则创建
                    if key_1 not in plot_data_keys:
                        plot_data[key_1] = {}
                    else:
                        pass
                    for k, key_2 in enumerate(same_class):
                        # 获取当前大类包含的数据集名称
                        plot_keys = plot_data[key_1].keys()
                        if key_2 not in plot_keys:
                            plot_data[key_1][key_2] = []
                        else:
                            pass
                        # #获取包含相同类别的数据集名称
                        keys = same_class.keys()
                        if data_name == key_2 and index_1 in same_sensor_same_class[key_1][key_2]:
                            print('''''''',index_1,same_sensor_same_class[key_1][key_2],key_1,data_name)
                            #当前数据集的所有类别

                                #为空时才执行

                                #for j, index_1 in enumerate(label_num):  #
                                #if index_1 in same_sensor_same_class[key_1][key_2]:
                            temp = sensors_over_class(data_0, gt, same_sensor_same_class[key_1][key_2],data_name, index_1)
                            print(temp)
                            if temp is not None:
                                plot_data[key_1][key_2].append(temp)
                            else:
                                pass



                    else:
                        pass

    print(plot_data.keys())
    print(plot_data['Water'])
    plot_curve_2(plot_data)
#相同传感器，相同类别
#plot_sensor_class(train_data_set,same_sensor_same_class)

#不同传感器，相同类别
#plot_sensor_class(train_data_set,diff_sensor_same_class)

#统计样本的数量
def sample_counter(data_set):
    total_class = [0] * len(data_set.keys())
    for index, key in enumerate(data_set.keys()):
        print(f'the {index + 1}_th data_set is processing ............................................')
        data_set_name = key
        # print(key,data_set[key])
        # 读取数据
        data_0, gt_0 = read_raw_data(key, data_set[key])
        info_check(data_0, gt_0)


#sample_counter(train_data_set)

#查看同一个数据集中近似类别
def plot_same_dataset(data_set):
    for index, key in enumerate(data_set.keys()):
        print(f'the {index + 1}_th data_set is processing ............................................')
        data_name = data_set[key]
        # print(key,data_set[key])
        class_id_list = jinsi_same_dataset[key]
        if len(class_id_list) == 0:
            print(f'the {index + 1}_th data_set is None')
        else:
            # 读取数据
            data_0, gt_0 = read_raw_data(key, data_set[key])
            data_0 = (data_0 * 1.0 - data_0.min()) / (data_0.max() - data_0.min())
            plot_curve_1(data_0, data_name, gt_0, class_id_list)

#plot_same_dataset(train_data_set)

def train_data_process(data_set,Threshold,num_sample = 200,learning_way = 'meta_learning'):
    print('the train data_set is processing ...............................')
    #记录每个数据集的类别的数量
    total_class = [0] * len(data_set.keys())
    for index,keys in enumerate(data_set.keys()):
        print(f'the {index+1}_th data_set is processing ............................................')
        data_set_name = keys
        print(keys,data_set[keys])
        #读取数据
        data_0, gt_0 = read_raw_data(keys,data_set[keys])
        #统一波长范围
        #print('查看列表',length_scale[key])。1000nm之前和之后的数据
        current_data,remain_data = unif_wave_legth(length_scale_train[keys],1000,data_0)
        print(current_data.shape,remain_data.shape)
        #统一波段数量

        #处理1000nm之前的数据
        #current_data = data_0
        print('shape of current_data',current_data.shape)
        threshold = Threshold
        #img = data
        img = unif_channel_num(current_data,threshold)
        img = (img * 1.0 - img.min()) / (img.max() - img.min())



        [m, n, b] = img.shape  # height、width、channel
        num_col = n
        #print(n)
        #label_num = gt.max()  # 最大为9，即除0外包括9类
        PATCH_SIZE = 16  # 每一个patch边长大小为9

        # padding the hyperspectral images  填充高光谱图像避免切到边界
        img_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE, b),
                            dtype=np.float32)  # height和width都增加了PATCH_SIZE,目前还是0填充
        # 将高光谱放在中间
        img_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE), :] = img[:, :, :]

        # 填充边缘
        for i in range(PATCH_SIZE):
            img_temp[i, :, :] = img_temp[2 * PATCH_SIZE - i, :, :]
            img_temp[m + PATCH_SIZE + i, :, :] = img_temp[m + PATCH_SIZE - i - 2, :, :]

        for i in range(PATCH_SIZE):
            img_temp[:, i, :] = img_temp[:, 2 * PATCH_SIZE - i, :]
            img_temp[:, n + PATCH_SIZE + i, :] = img_temp[:, n + PATCH_SIZE - i - 2, :]

        img = img_temp

        # 在边缘填充标签
        gt_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE), dtype=np.int8)  # 上下左右各多了一个patch_size大小
        gt_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE)] = gt_0[:, :]
        gt = gt_temp

        #填充之后的图像大小
        [m, n, b] = img.shape
        # count = 0 #统计有多少个中心像素类别不为0的patch


        # 用来暂存base_class
        output_dict = collections.defaultdict(list)  # 返回一个具有默认键值的字典


        #为了方便获取数据，单独获取每个数据集的patch
        negnected_class = []
        for i in range(PATCH_SIZE, m - PATCH_SIZE):  # heiht:填充之前的大小
            for j in range(PATCH_SIZE, n - PATCH_SIZE):  # width:填充之前的大小
                if gt[i, j] == 0 or gt[i, j] in classes_same_with_target[keys]:# or gt[i, j] in classes_same_in_source[keys]:
                    #print(f'current neglected class in dataset {keys} is the {gt[i, j]}_th class')
                    if gt[i, j] not in negnected_class:
                        negnected_class.append(gt[i, j])
                    continue
                else:
                    # count += 1
                    temp_data_, temp_data = Patch(img, i, j, PATCH_SIZE)  # 切图块,第二个返回值是没有展平的patch
                    #print('shape',temp_data_.shape)
                    # temp_label = np.zeros((1, label_num), dtype=np.int8)  # temp_label为一行九列[0,1,2,....,7,8]表示类别
                    # temp_label[0, gt[i, j] - 1] = 1
                    temp_label = gt[i, j] - 1  # 直接用0-8表示，不用独热编码  获取类别标签
                    output_dict[temp_label].append(temp_data_)  # 加上已经统计的类别数量
        print(f'current neglected class in dataset {keys} is:',negnected_class)


        #对每个类别的样本数量进行判断，如果小于阈值，某些类别的编号会被跳过

        base_data = []
        current_class_num = 0 # 样本的数量多于200的类别的数量
        key_name_super_200 = [] #当前数据集中样本数量多余200的类别的键
        for i, key_1 in enumerate(output_dict.keys()):
            # 如果是元学习，每个类别的数量取固定值
            if learning_way == 'meta_learning':
                if len(output_dict[key_1]) > num_sample:
                    key_name_super_200.append(key_1)
                    np.random.shuffle(output_dict[key_1])
                    # print('shape of ',np.array(output_dict[key]).shape)
                    temp = output_dict[key_1][:num_sample]
                    #print(np.array(temp).shape)
                    output_dict[key_1] = temp
                    current_class_num += 1
                else:
                    print('查看样本数量小于200个类别',i,len(output_dict[key_1]))
                    continue
            #如果是batch_leaning,每个类别最多取 num_sample个，样本数量少于num_sample个的类别全部取
            if learning_way == 'batch_learning':

                if len(output_dict[key_1]) >= num_sample:

                    key_name_super_200.append(key_1)
                    # print('shape of ',np.array(output_dict[key]).shape)
                    temp = output_dict[key_1][:num_sample]
                else:
                    key_name_super_200.append(key_1)
                    np.random.shuffle(output_dict[key_1])
                    temp = output_dict[key_1][:len(output_dict[key_1])] #全部取
                    print('查看样本数量小于200个类别', i, len(output_dict[key_1]))

                output_dict[key_1] = temp
                current_class_num += 1


        total_class[index] = current_class_num
        #从字典中解析出来，方便保存为h5py文件。
        data = []
        label = []


        for i, key in enumerate(key_name_super_200):
            data += output_dict[key]
            label_temp = [i] * len(output_dict[key])
            label += label_temp
            print(f'数据集{keys}的第{i}类别有{len(output_dict[key])}个样本')

        #保存文件
        # 生成的数据文件保存路径
        #print(np.array(data).shape)
        #print(np.array(label).shape)
        n_class = len(output_dict.keys())
        #save_path = pathlib.Path('./data_set/raw_source_data_pre1000nm').absolute()
        #save_path = dir + 'data_set/raw_source_data_pre1000nm/'
        save_path = r'F:\FSCF_SSL_2023_main\FSCF_SSL_2023_main\datasets\raw_source_data_pre1000nm'

        #print('查看文件保存路径',save_path )
        '''
        注意：为了以后使用方便，希望保存处理好的数据，然而将每个处理好数据集单独保存为.mat文件没有意义，因为每个数据集的样本数量、类别数量都可能发生了改变，
        所以保存每个文件为.h5文件。使用的时候读取.h5文件即可。
        '''
        f = h5py.File(save_path + f'\{data_set_name}_{n_class}_{num_sample}_labeled_patch_size_{2*PATCH_SIZE+1}_{learning_way}.h5', 'w')
        f['data'] = data
        f['label'] = label
        f.close()


        '''#处理1000nm之后的数据
        if  remain_data.shape[2] > 50:
            print('shape of remain_data', remain_data.shape)
            threshold = Threshold
            # img = data
            img = unif_channel_num(remain_data, threshold)
            img = (img * 1.0 - img.min()) / (img.max() - img.min())

            [m, n, b] = img.shape  # height、width、channel
            num_col = n
            # print(n)
            label_num = gt.max()  # 最大为9，即除0外包括9类
            PATCH_SIZE = 4  # 每一个patch边长大小为9

            # padding the hyperspectral images  填充高光谱图像避免切到边界
            img_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE, b),
                                dtype=np.float32)  # height和width都增加了PATCH_SIZE,目前还是0填充
            # 将高光谱放在中间
            img_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE), :] = img[:, :, :]

            # 填充边缘
            for i in range(PATCH_SIZE):
                img_temp[i, :, :] = img_temp[2 * PATCH_SIZE - i, :, :]
                img_temp[m + PATCH_SIZE + i, :, :] = img_temp[m + PATCH_SIZE - i - 2, :, :]

            for i in range(PATCH_SIZE):
                img_temp[:, i, :] = img_temp[:, 2 * PATCH_SIZE - i, :]
                img_temp[:, n + PATCH_SIZE + i, :] = img_temp[:, n + PATCH_SIZE - i - 2, :]

            img = img_temp

            # 在边缘填充标签
            gt_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE), dtype=np.int8)  # 上下左右各多了一个patch_size大小
            gt_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE)] = gt_0[:, :]
            gt = gt_temp

            # 填充之后的图像大小
            [m, n, b] = img.shape
            # count = 0 #统计有多少个中心像素类别不为0的patch

            # 用来暂存base_class
            output_dict = collections.defaultdict(list)  # 返回一个具有默认键值的字典

            # 为了方便获取数据，单独获取每个数据集的patch
            for i in range(PATCH_SIZE, m - PATCH_SIZE):  # heiht:填充之前的大小
                for j in range(PATCH_SIZE, n - PATCH_SIZE):  # width:填充之前的大小
                    #print(keys)
                    #print( classes_same_with_target[keys] , classes_same_in_sourcekeys])
                    if gt[i, j] == 0 or gt[i, j] in classes_same_with_target[keys]:#or gt[i, j] in classes_same_in_source[keys]:
                        continue
                    else:
                        # count += 1
                        temp_data_, temp_data = Patch(img, i, j, PATCH_SIZE)  # 切图块,第二个返回值是没有展平的patch
                        # print('shape',temp_data_.shape)
                        # temp_label = np.zeros((1, label_num), dtype=np.int8)  # temp_label为一行九列[0,1,2,....,7,8]表示类别
                        # temp_label[0, gt[i, j] - 1] = 1
                        temp_label = gt[i, j] - 1  # 直接用0-8表示，不用独热编码  获取类别标签
                        output_dict[temp_label].append(temp_data_)  # 加上已经统计的类别数量

            # 对每个类别的样本数量进行判断，如果小于阈值，某些类别的编号会被跳过

            base_data = []
            current_class_num = 0  # 样本的数量多于200的类别的数量
            key_name_super_200 = []  # 当前数据集中样本数量多余200的类别的键
            for i, key_1 in enumerate(output_dict.keys()):

                if len(output_dict[key_1]) > num_sample:
                    key_name_super_200.append(key_1)
                    np.random.shuffle(output_dict[key_1])
                    # print('shape of ',np.array(output_dict[key]).shape)
                    temp = output_dict[key_1][:num_sample]
                    # print(np.array(temp).shape)
                    output_dict[key_1] = temp
                    current_class_num += 1
                else:
                    print('查看样本数量小于200个类别', i, len(output_dict[key_1]))
                    continue
            total_class[index] = current_class_num
            # 从字典中解析出来，方便保存为h5py文件。
            data = []
            label = []

            for i, key in enumerate(key_name_super_200):
                data += output_dict[key]
                label_temp = [i] * len(output_dict[key])
                label += label_temp
                # print(label_temp)

            # 保存文件
            # 生成的数据文件保存路径
            # print(np.array(data).shape)
            # print(np.array(label).shape)
            n_class = len(output_dict.keys())
            save_path = pathlib.Path('./data_set/raw_source_data_after1000nm').absolute()
            # print('查看文件保存路径',save_path )
            f = h5py.File(save_path / f'{data_set_name}_{n_class}_classes_{num_sample}_labeled.h5', 'w')
            f['data'] = data
            print('shape of data', np.array(data).shape)
            f['label'] = label
            f.close()'''
        print('class_num of current data_set is', total_class[index])
    print('total class_num of all data_set is', sum(total_class))

#train_data_process(train_data_set,100,200,'meta_learning')#第三个参数为波段数量的阈值,#第二个参数为每个类别样本的数量阈值，
######################################### 处理训练数据 #########################################################

######################################### 处理测试数据 #########################################################
'''
处理的方式和训练数据的处理方式大致相同，不同之处在于不对样本数量小于 200的类别进行处理;目标域需要保留所有样本用于测试，但是源域只需要保留部分样本。
xiong_an数据集因为太大，用作测试集时无法处理
'''
test_data_set = {'Indian_pines_corrected':'Indian_pines_corrected','3_Loukia':'Loukia','6_WHU_Hi_HanChuan':'WHU_Hi_HanChuan','17_Berlin':'Berlin','15_Houston_2018':'Houston'}
#'Salinas_corrected':[],'Pavia':[],'PaviaU':[],'Indian_pines_corrected':[], ,'Salinas_corrected':'Salinas_corrected','PaviaU':'PaviaU','Indian_pines_corrected':'Indian_pines_corrected'}
length_scale_test = {'3_Loukia': [400, 2500],'6_WHU_Hi_HanChuan':[400,1000],'17_Berlin':[400,2500],'Indian_pines_corrected':[400,2500],'15_Houston_2018':[380, 1050]}
'''test_data_set = {'Indian_pines_corrected':'Indian_pines_corrected',
'2_Dioni':'Dioni','3_Loukia':'Loukia','4_Xiong_an':'Xiong_an','5_Xuzhou':'Xuzhou','6_WHU_Hi_HanChuan':'WHU_Hi_HanChuan',
            '7_WHU_Hi_HongHu':'WHU_Hi_HongHu','8_WHU_Hi_LongKou':'WHU_Hi_LongKou','13_KSC':'KSC','14_Houston_2013':'Houston','17_Berlin':'Berlin','17_Berlin':[400,2500],
                    }
length_scale_test = {'Indian_pines_corrected':[400,2500],
                     '2_Dioni':[400,2500],, '4_Xiong_an':[400,1000],'5_Xuzhou':[415,2508],'6_WHU_Hi_HanChuan':[400,1000],
            '7_WHU_Hi_HongHu':[400,1000],'8_WHU_Hi_LongKou':[400,1000],
                     '13_KSC': [400, 2500],
                     '14_Houston_2013':    [380, 1050]
                    }'''

def save_data(path,data_name,data):
    '''
    :param path:
    :param data_name: 数据集名字
    :param data: 数据本身
    :return:
    '''
    print('查看保存数据的信息：',data.shape)
    if not os.path.isdir(f'{path}'):
        os.makedirs(path)
    save_path = f'{path}//{data_name}.mat'
    sio.savemat(save_path,{f'{data_name}':data.astype(np.float32)})
    print('Save processed target data successfully')

#save_data('1,2','d',3)

def test_data_process(data_set,Threshold):
    print('the test data_set is processing ...............................')
    #记录每个数据集的类别的数量
    total_class = [0] * len(data_set.keys())
    for index,key in enumerate(data_set.keys()):
        print(f'the {index+1}_th data_set is processing ............................................')
        data_set_name = key
        #print(key,data_set[key])
        #读取数据
        data, gt = read_raw_data(key,data_set[key])
        current_data, remain_data = unif_wave_legth(length_scale_test[key],1000,data)#波长上界必须学1000，因为为了获取更多信息，以范围大的为准
        print(current_data.shape, remain_data.shape)
        #统一波段数量
        threshold = Threshold
        #img = unif_channel_num(data,threshold)
         #不要统一波段数量，尽可能保留数据信息

        img = unif_channel_num(current_data, threshold)

        #保存统一波长和波段数量之后的数据
        save_data(f'./processed_target_data',data_set[key],img)

        img = (img * 1.0 - img.min()) / (img.max() - img.min())

        del data

        [m, n, b] = img.shape  # height、width、channel
        num_col = n
        #print(n)
        label_num = gt.max()  # 最大为9，即除0外包括9类
        PATCH_SIZE = 16  # 每一个patch边长大小为9

        # padding the hyperspectral images  填充高光谱图像避免切到边界
        img_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE, b),
                            dtype=np.float32)  # height和width都增加了PATCH_SIZE,目前还是0填充
        # 将高光谱放在中间
        img_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE), :] = img[:, :, :]

        # 填充边缘
        for i in range(PATCH_SIZE):
            img_temp[i, :, :] = img_temp[2 * PATCH_SIZE - i, :, :]
            img_temp[m + PATCH_SIZE + i, :, :] = img_temp[m + PATCH_SIZE - i - 2, :, :]

        for i in range(PATCH_SIZE):
            img_temp[:, i, :] = img_temp[:, 2 * PATCH_SIZE - i, :]
            img_temp[:, n + PATCH_SIZE + i, :] = img_temp[:, n + PATCH_SIZE - i - 2, :]

        img = img_temp

        # 在边缘填充标签
        gt_temp = np.zeros((m + 2 * PATCH_SIZE, n + 2 * PATCH_SIZE), dtype=np.int8)  # 上下左右各多了一个patch_size大小
        gt_temp[PATCH_SIZE:(m + PATCH_SIZE), PATCH_SIZE:(n + PATCH_SIZE)] = gt[:, :]
        gt = gt_temp

        #填充之后的图像大小
        [m, n, b] = img.shape
        # count = 0 #统计有多少个中心像素类别不为0的patch


        # 用来暂存base_class
        output_dict = collections.defaultdict(list)  # 返回一个具有默认键值的字典


        #为了方便获取数据，单独获取每个数据集的patch
        for i in range(PATCH_SIZE, m - PATCH_SIZE):  # heiht:填充之前的大小
            for j in range(PATCH_SIZE, n - PATCH_SIZE):  # width:填充之前的大小
                if gt[i, j] == 0:
                    continue
                else:
                    # count += 1
                    temp_data_, temp_data = Patch(img, i, j, PATCH_SIZE)  # 切图块,第二个返回值是没有展平的patch
                    #print('shape',temp_data_.shape)
                    # temp_label = np.zeros((1, label_num), dtype=np.int8)  # temp_label为一行九列[0,1,2,....,7,8]表示类别
                    # temp_label[0, gt[i, j] - 1] = 1
                    temp_label = gt[i, j] - 1  # 直接用0-8表示，不用独热编码  获取类别标签
                    output_dict[temp_label].append(temp_data_)  # 加上已经统计的类别数量


        #对每个类别的样本数量进行判断，如果小于阈值，某些类别的编号会被跳过


        current_class_num = len(output_dict.keys()) # 样本的数量多于200的类别的数量


        total_class[index] = current_class_num
        #从字典中解析出来，方便保存为h5py文件。
        data = []
        label = []

        for i, key in enumerate(output_dict.keys()):
            data += output_dict[key]
            label_temp = [i] * len(output_dict[key])
            label += label_temp
            #print(label_temp)
        #保存文件
        # 生成的数据文件保存路径
        #print(np.array(data).shape)
        #print(np.array(label).shape)
        n_class = len(output_dict.keys())
        #save_path = pathlib.Path('./data_set/raw_target_data').absolute()
        #save_path = dir + 'data_set/raw_target_data/'
        save_path =  r'F:\FSCF_SSL_2023_main\FSCF_SSL_2023_main\datasets\target_domain'
        #print('查看文件保存路径',save_path )
        f = h5py.File(save_path + f'\{data_set_name}_{n_class}_classes_{2*PATCH_SIZE+1}_patch_size_100_channel_labeled.h5', 'w')
        f['data'] = data
        print('shape of data',np.array(data).shape)
        f['label'] = label
        f.close()
        print('class_num of current data_set is',total_class[index])
    print('total class_num of all data_set is',sum(total_class))

test_data_process(test_data_set,100)#第二个参数为波段数量
######################################### 处理测试数据 #########################################################
