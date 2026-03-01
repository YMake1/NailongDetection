@echo off
chcp 65001 >nul

if exist .\logs\logs (
    echo 删除 .\logs\logs 文件夹中的所有文件...
    del /q .\logs\logs\*
)

if exist .\logs\tensorboard (
    echo 正在递归删除 .\logs\tensorboard 文件夹中的所有内容...
    for /d %%d in (.\logs\tensorboard\*) do rd /s /q "%%d"
    del /q .\logs\tensorboard\*
)

if exist .\logs\models\resnet50 (
    echo 删除 .\logs\models\resnet50 文件夹中的所有文件...
    del /q .\logs\models\resnet50\*
)

if exist .\logs\models\resnest50 (
    echo 删除 .\logs\models\resnest50 文件夹中的所有文件...
    del /q .\logs\models\resnest50\*
)

if exist .\logs\models\resnet50se (
    echo 删除 .\logs\models\resnet50se 文件夹中的所有文件...
    del /q .\logs\models\resnet50se\*
)

if not exist .\logs\models\resnet50 (
    mkdir .\logs\models\resnet50
)
if not exist .\logs\models\resnest50 (
    mkdir .\logs\models\resnest50
)

if exist .\logs\models\pretrained\resnet50-19c8e357.pth (
    echo 复制并重命名 resnet50 预训练模型...
    copy /y .\logs\models\pretrained\resnet50-19c8e357.pth .\logs\models\resnet50\resnet50.pth
) else (
    echo 未找到 resnet50-19c8e357.pth 文件！
)

if exist .\logs\models\pretrained\resnet50-19c8e357.pth (
    echo 复制并重命名 resnet50 预训练模型...
    copy /y .\logs\models\pretrained\resnet50-19c8e357.pth .\logs\models\resnet50se\resnet50se.pth
) else (
    echo 未找到 resnet50-19c8e357.pth 文件！
)

if exist .\logs\models\pretrained\resnest50-528c19ca.pth (
    echo 复制并重命名 resnest50 预训练模型...
    copy /y .\logs\models\pretrained\resnest50-528c19ca.pth .\logs\models\resnest50\resnest50.pth
) else (
    echo 未找到 resnest50-528c19ca.pth 文件！
)

echo 操作完成！
