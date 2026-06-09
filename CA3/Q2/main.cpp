#include <iostream>
#include <complex>
#include "omp.h"
#include <vector>
#include <opencv2/opencv.hpp>
using namespace cv;  
using namespace std;

void computingJuliaSerial(vector<vector<int>>& complexPlane,int numOfIterations,double threshold,complex<double> c
                        ,double minX,double maxX,double minY,double maxY,int width,int height) {
    
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
            complex<double> z(minX + x * (maxX - minX) / width,minY + y * (maxY - minY) / height);
            int i=0;
            for (; i<numOfIterations;++i) {
                z = z * z + c;
                if (norm(z) > threshold*threshold)
                    break;
            }
            complexPlane[x][y] = i;
        }
    }
}
void plotingJuliaSerial (vector<vector<int>>& complexPlane,int numOfIterations,int width,int height,Mat &img) {
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
            int it = complexPlane[x][y];

            if (it == numOfIterations) {
                img.at<Vec3b>(y, x) = Vec3b(128, 128, 128);
            } else {
                double t = (double)it / numOfIterations;
                uchar r = (uchar)(9*(1-t)*t*t*t*255);
                uchar g = (uchar)(15*(1-t)*(1-t)*t*t*255);
                uchar b = (uchar)(8.5*(1-t)*(1-t)*(1-t)*t*255);
                img.at<Vec3b>(y, x) = Vec3b(b, g, r);
            }
        }
    }
    
}
void implementationSerial(vector<vector<int>>& complexPlane,int numOfIterations,double threshold,complex<double> c
                        ,double minX,double maxX,double minY,double maxY,int width,int height,Mat &img) {
    computingJuliaSerial(complexPlane,numOfIterations, threshold,c,minX,maxX,minY,maxY,width,height);
    plotingJuliaSerial(complexPlane,numOfIterations,width,height,img);
}
void computingJuliaParallel(vector<vector<int>>& complexPlane,int numOfIterations,double threshold,complex<double> c
    ,double minX,double maxX,double minY,double maxY,int width,int height) {
    #pragma omp parallel for num_threads(16) schedule(dynamic)
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
            complex<double> z(minX + x * (maxX - minX) / width,minY + y * (maxY - minY) / height);
            int i=0;
            for (; i<numOfIterations;++i) {
                z = z * z + c;
                if (norm(z) > threshold*threshold)
                    break;
            }
            complexPlane[x][y] = i;
        }
    }
}
void plotingJuliaParallel (vector<vector<int>>& complexPlane,int numOfIterations,int width,int height,Mat &img) {
    #pragma omp parallel for num_threads(16) schedule(dynamic) shared(img)
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
        int it = complexPlane[x][y];

        if (it == numOfIterations) {
            img.at<Vec3b>(y, x) = Vec3b(128, 128, 128);
        } else {
            double t = (double)it / numOfIterations;
            uchar r = (uchar)(9*(1-t)*t*t*t*255);
            uchar g = (uchar)(15*(1-t)*(1-t)*t*t*255);
            uchar b = (uchar)(8.5*(1-t)*(1-t)*(1-t)*t*255);
            img.at<Vec3b>(y, x) = Vec3b(b, g, r);
        }
        }
    }
}
void implementationParallel(vector<vector<int>>& complexPlane,int numOfIterations,double threshold,complex<double> c
    ,double minX,double maxX,double minY,double maxY,int width,int height,Mat &img) {
    computingJuliaParallel(complexPlane,numOfIterations, threshold,c,minX,maxX,minY,maxY,width,height);
    plotingJuliaParallel(complexPlane,numOfIterations,width,height,img);
}
int main() {
    complex<double> c(0.355,0.355);
    complex<double> z(0.0,0.0);
    double minX = -1.5, maxX = 1.5;
    double minY = -1.5, maxY = 1.5;
    double threshold = 10;
    int numOfIterations = 1000;
    int width=640,height=480;

    Mat imgSerial(height, width, CV_8UC3); 
    Mat imgParallel(height, width, CV_8UC3); 
    vector<vector<int>> complexPlane(width, vector<int>(height, 0));
    auto start = chrono::high_resolution_clock::now();
    implementationSerial(complexPlane,numOfIterations, threshold,c,minX,maxX,minY,maxY,width,height,imgSerial);
    auto middle = chrono::high_resolution_clock::now();
    implementationParallel(complexPlane,numOfIterations, threshold,c,minX,maxX,minY,maxY,width,height,imgParallel);
    auto end = chrono::high_resolution_clock::now();
    //output check
    //imshow("Julia Set Serial", imgSerial);
    //waitKey(0);
    //imshow("Julia Set Parallel", imgParallel);
    //waitKey(0);

    chrono::duration<double> serialTime = middle - start;
    chrono::duration<double> parallelTime = end - middle;
    double seconds = serialTime.count();
    double cpuGHz = 2.3; 
    double cycles = seconds * cpuGHz * 1e9;
    cout << "Time Serial: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial: " << cycles << endl;
    seconds = parallelTime.count();
    double cycles2 = seconds * cpuGHz * 1e9;
    cout << "Time Parallel: " << seconds << " s\n";
    cout << "Estimated CPU cycles Parallel: " << cycles2 << endl;
    cout << "Speed-up: " << float(cycles)/float(cycles2) << endl;
    return 0;
}