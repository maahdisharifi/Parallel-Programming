#include <iostream>
#include <cuda_runtime.h>
#include <string>
#include <sstream>
#include <algorithm>
#include <opencv2/opencv.hpp>
using namespace std;
#define MAX_TEMPLATE_SIZE 65536
__constant__ unsigned char d_templ[MAX_TEMPLATE_SIZE];

__global__ void calcMatch(unsigned char* d_img,unsigned char* d_outImg,int widthImg,int heightImg,int widthTemplate,int heightTemplate) {
    float maxSSD = (float)(widthTemplate * heightTemplate * 3 * 255 * 255);  
            
    int j =  blockIdx.x * blockDim.x + threadIdx.x;
    int n =  blockIdx.y * blockDim.y + threadIdx.y;
    if ((j >= (widthImg - widthTemplate + 1)) || (n >= (heightImg - heightTemplate + 1)))
        return;
    unsigned int ssd = 0;
    unsigned char a,b;
    for (int k = 0 ; k <  heightTemplate; k++) 
        for (int l = 0 ; l <  widthTemplate; l++) {
            for (int c = 0; c < 3; c++) {
                a = d_templ[(k * widthTemplate + l)*3 + c] ;
                b = d_img[(n * widthImg + j + k * widthImg + l)*3 + c];
                ssd += (a - b) * (a - b);
            }
        }                         
    d_outImg[n * (widthImg - widthTemplate + 1) + j] = (unsigned char)(255.0f * (float)(ssd) / maxSSD);
}
inline void parseInput(char* argv[],int& widthImg,int& heightImg,int& widthTemplate,int& heightTemplate) {
    string imgSizeStr = argv[1];
    replace(imgSizeStr.begin(), imgSizeStr.end(), 'x', ' ');
    stringstream ss1(imgSizeStr);
    ss1 >> widthImg >> heightImg;

    string templSizeStr = argv[2];
    replace(templSizeStr.begin(), templSizeStr.end(), 'x', ' ');
    stringstream ss2(templSizeStr);
    ss2 >> widthTemplate >> heightTemplate;

}
int main(int argc,char* argv[]) {
    if (argc != 3) {
        cout << "Usage: main.exe <ImageSize> <TemplateSize>\n";
        cout << "Example: main.exe 640x480 48x36\n";
        return -1;
    }
    int widthImg,heightImg,widthTemplate,heightTemplate;

    parseInput(argv,widthImg,heightImg,widthTemplate,heightTemplate);
    
    cv::Mat img = cv::imread("img.png");
    cv::Mat templ = cv::imread("template.png");
    if ((img.cols != heightImg) || (img.rows != widthImg)) {
        cv::resize(img, img, cv::Size(widthImg, heightImg));
        cout << "Resized main image to: " << widthImg << " x " << heightImg << "\n";
    }
    if ((templ.cols != heightTemplate) || (templ.rows != widthTemplate)) {
        cv::resize(templ, templ, cv::Size(widthTemplate, heightTemplate));
        cout << "Resized template to: " << widthTemplate << " x " << heightTemplate << "\n";
    }
    unsigned char* d_img;
    unsigned char* d_outImg, *h_outImg;
    size_t templateSize = widthTemplate * heightTemplate * sizeof(unsigned char) * 3;
    size_t imgSize = widthImg * heightImg * sizeof(unsigned char) * 3;
    size_t outImgSize = (widthImg - widthTemplate + 1) * (heightImg - heightTemplate + 1) * sizeof(unsigned char);
    h_outImg = (unsigned char *) malloc(outImgSize * sizeof (unsigned char));

    cudaMemcpyToSymbol(d_templ, templ.data, templateSize);
    
    cudaMalloc(&d_img, imgSize);
    cudaMemcpy(d_img, img.data, imgSize, cudaMemcpyHostToDevice);
    cudaMalloc(&d_outImg, outImgSize);
    dim3 block(32, 32);
    dim3 grid(
        (widthImg - widthTemplate + block.x) / block.x,
        (heightImg - heightTemplate + block.y) / block.y
    );
    cv::imshow("Base Image", img);
    cv::waitKey(0);
    cv::imshow("Template", templ);
    cv::waitKey(0);
    calcMatch<<<grid,block>>>(d_img,d_outImg, widthImg, heightImg, widthTemplate, heightTemplate);

    cudaDeviceSynchronize();
    cudaMemcpy(h_outImg, d_outImg, outImgSize, cudaMemcpyDeviceToHost);

    cv::Mat matchImg(heightImg - heightTemplate + 1, widthImg  - widthTemplate  + 1, CV_8UC1, h_outImg);
    cv::imshow("SSD Match", matchImg);
    cv::waitKey(0);

    int bestX = 0, bestY = 0;
    unsigned char minVal = 255;

    int outH = heightImg - heightTemplate + 1;
    int outW = widthImg  - widthTemplate  + 1;
    for (int y = 0; y < outH; y++) {
        for (int x = 0; x < outW; x++) {
            unsigned char v = h_outImg[y * outW + x];
            if (v < minVal) {
                minVal = v;
                bestX = x;
                bestY = y;
            }
        }
    }
    cv::rectangle(
        img,
        cv::Point(bestX, bestY),
        cv::Point(bestX + widthTemplate, bestY + heightTemplate),
        cv::Scalar(255, 255, 255),
        2
    );
    cv::imshow("Best Match", img);
    cv::waitKey(0);

    cudaFree(d_img);
    cudaFree(d_outImg);
    free(h_outImg);

    return 0;
}
