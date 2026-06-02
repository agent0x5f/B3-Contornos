#include <iostream>
#include <filesystem>
#include <vector>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

cv::Mat cargarImagenBinaria(const std::string& ruta) {
    return cv::imread(ruta, cv::IMREAD_GRAYSCALE);
}

double distanciaPerpendicular(cv::Point pt, cv::Point lineaInicio, cv::Point lineaFin) {
    double dx = lineaFin.x - lineaInicio.x;
    double dy = lineaFin.y - lineaInicio.y;

    if (dx == 0 && dy == 0) {
        dx = pt.x - lineaInicio.x;
        dy = pt.y - lineaInicio.y;
        return std::sqrt(dx * dx + dy * dy);
    }

    double numerador = std::abs(dy * pt.x - dx * pt.y + lineaFin.x * lineaInicio.y - lineaFin.y * lineaInicio.x);
    double denominador = std::sqrt(dx * dx + dy * dy);
    return numerador / denominador;
}

void ramerDouglasPeucker(const std::vector<cv::Point>& puntos, double epsilon, std::vector<cv::Point>& salida) {
    if (puntos.size() < 2) return;

    double maxDistancia = 0.0;
    size_t indiceMax = 0;
    size_t fin = puntos.size() - 1;

    for (size_t i = 1; i < fin; ++i) {
        double dist = distanciaPerpendicular(puntos[i], puntos[0], puntos[fin]);
        if (dist > maxDistancia) {
            maxDistancia = dist;
            indiceMax = i;
        }
    }

    if (maxDistancia > epsilon) {
        std::vector<cv::Point> subLista1(puntos.begin(), puntos.begin() + indiceMax + 1);
        std::vector<cv::Point> subLista2(puntos.begin() + indiceMax, puntos.end());

        std::vector<cv::Point> recResult1;
        std::vector<cv::Point> recResult2;

        ramerDouglasPeucker(subLista1, epsilon, recResult1);
        ramerDouglasPeucker(subLista2, epsilon, recResult2);

        salida.assign(recResult1.begin(), recResult1.end() - 1);
        salida.insert(salida.end(), recResult2.begin(), recResult2.end());
    } else {
        salida.push_back(puntos[0]);
        salida.push_back(puntos[fin]);
    }
}

int dxDir[8] = {1, 1, 0, -1, -1, -1, 0, 1};
int dyDir[8] = {0, 1, 1, 1, 0, -1, -1, -1};

void ejecutarMotorContornos(const cv::Mat& binaria) {
    std::cout << "[Modulo] Iniciando extraccion de fronteras..." << std::endl;
    int startX = -1, startY = -1;
    for (int y = 0; y < binaria.rows; y++) {
        for (int x = 0; x < binaria.cols; x++) {
            if (binaria.at<uchar>(y, x) >= 127) {
                startX = x;
                startY = y;
                break;
            }
        }
        if (startX != -1) break;
    }

    if (startX == -1) {
        std::cout << "Error: No se encontro ningun objeto segmentado." << std::endl;
        return;
    }

    std::vector<cv::Point> contornoCrudo;
    std::vector<int> codigoCadena;
    int curX = startX, curY = startY;
    int dirBusqueda = 0;

    do {
        contornoCrudo.push_back(cv::Point(curX, curY));
        int dirEncontrada = -1;
        int proximoX = curX, proximoY = curY;

        for (int i = 0; i < 8; i++) {
            int dirPrueba = (dirBusqueda + i) % 8;
            int nx = curX + dxDir[dirPrueba];
            int ny = curY + dyDir[dirPrueba];

            if (nx >= 0 && nx < binaria.cols && ny >= 0 && ny < binaria.rows) {
                if (binaria.at<uchar>(ny, nx) >= 127) {
                    dirEncontrada = dirPrueba;
                    proximoX = nx;
                    proximoY = ny;
                    break;
                }
            }
        }

        if (dirEncontrada == -1) break;
        codigoCadena.push_back(dirEncontrada);
        curX = proximoX;
        curY = proximoY;
        dirBusqueda = (dirEncontrada + 5) % 8;

    } while (curX != startX || curY != startY);

    contornoCrudo.push_back(cv::Point(startX, startY));

    std::cout << "-> Codigo de Cadena extraido (longitud " << codigoCadena.size() << ")" << std::endl;

    std::vector<int> numeroForma;
    for (size_t i = 0; i < codigoCadena.size(); i++) {
        int actual = codigoCadena[i];
        int anterior = (i == 0) ? codigoCadena.back() : codigoCadena[i - 1];
        int diff = (actual - anterior);
        if (diff < 0) diff += 8;
        numeroForma.push_back(diff);
    }

    std::cout << "-> Numero de Forma derivado correctamente." << std::endl;

    double toleranciaEpsilon = 8.0;
    std::vector<cv::Point> pol;
    ramerDouglasPeucker(contornoCrudo, toleranciaEpsilon, pol);

    if (pol.empty()) return;
    if (pol.front() == pol.back()) {
        pol.pop_back();
    }

    int numEsquinas = 0;
    double umbralAngulo = 45.0;

    cv::Mat visualizacion;
    cv::cvtColor(binaria, visualizacion, cv::COLOR_GRAY2BGR);
    visualizacion *= 0.3;

    int n = pol.size();
    for (int i = 0; i < n; ++i) {
        cv::Point pAnt = pol[(i - 1 + n) % n];
        cv::Point pAct = pol[i];
        cv::Point pSig = pol[(i + 1) % n];

        double v1x = pAct.x - pAnt.x;
        double v1y = pAct.y - pAnt.y;
        double v2x = pSig.x - pAct.x;
        double v2y = pSig.y - pAct.y;

        double dot = v1x * v2x + v1y * v2y;
        double det = v1x * v2y - v1y * v2x;

        double anguloRad = std::atan2(std::abs(det), dot);
        double anguloGrados = anguloRad * 180.0 / CV_PI;

        cv::line(visualizacion, pAct, pSig, cv::Scalar(255, 0, 0), 1);

        if (anguloGrados >= umbralAngulo) {
            numEsquinas++;
            cv::circle(visualizacion, pAct, 5, cv::Scalar(0, 0, 255), -1);
        } else {
            cv::circle(visualizacion, pAct, 2, cv::Scalar(0, 255, 0), -1);
        }
    }

    double factorEsquinas = (double)numEsquinas / (double)contornoCrudo.size();

    std::cout << "-> Vertices reducidos (Douglas-Peucker): " << n << std::endl;
    std::cout << "-> Esquinas afiladas detectadas: " << numEsquinas << std::endl;
    std::cout << "-> Factor de esquinas evaluado: " << factorEsquinas << std::endl;

    cv::imwrite("c_analisis_contornos_output.jpg", visualizacion);
    std::cout << "-> Archivo visual generado: 'c_analisis_contornos_output.jpg'" << std::endl;
}

int main() {

    std::string inputPath = "b_otsu_output.jpg";
    if (!fs::exists(inputPath)) {
        std::cout << "Error: No se encontro 'b_otsu_output.jpg'" << std::endl;
        return -1;
    }

    cv::Mat binaria = cargarImagenBinaria(inputPath);
    if (binaria.empty()) return -1;

    ejecutarMotorContornos(binaria);

    std::cout << "Procesamiento de la Agrupacion C finalizado." << std::endl;
    return 0;
}