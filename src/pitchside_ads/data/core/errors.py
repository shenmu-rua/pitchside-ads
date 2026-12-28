"""数据模块里用户能处理的错误：标注写得不对、图片打不开。命令行会把它们显示成“错误：……”“提示：……”。"""

from pitchside_ads.common.errors import PitchsideError


class AnnotationError(PitchsideError):
    """标注文件有问题：格式不对、声明的图片尺寸与图片对不上、类别不在类别表里等。"""


class ImageReadError(PitchsideError):
    """图片打不开：文件损坏，或者根本不是图片。"""
