#include <set>
#include "Voxel.h"
#include <iomanip>
#include <cmath>

// Half-open projected edges assign a shared diagonal to one facet. At a
// silhouette both incident facets contribute, or neither does, preserving parity.
static bool ownsEdge(double edge, double dx, double dy, double sign)
{
    if (edge != 0.0) return sign * edge > 0.0;
    return sign * dy > 0.0 || (dy == 0.0 && sign * dx < 0.0);
}

static bool rayIntersectionDepth(const py::array_t<double>& mesh, int face, double x, double y,
                                 double depthOrigin, double& depth)
{
    const double ax = mesh.at(face, 0, 0) - x, ay = mesh.at(face, 1, 0) - y;
    const double bx = mesh.at(face, 0, 1) - x, by = mesh.at(face, 1, 1) - y;
    const double cx = mesh.at(face, 0, 2) - x, cy = mesh.at(face, 1, 2) - y;
    const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (area == 0.0) return false;
    const double sign = area > 0.0 ? 1.0 : -1.0;
    const double ab = ax * by - ay * bx;
    const double bc = bx * cy - by * cx;
    const double ca = cx * ay - cy * ax;
    if (!ownsEdge(ab, bx - ax, by - ay, sign) ||
        !ownsEdge(bc, cx - bx, cy - by, sign) ||
        !ownsEdge(ca, ax - cx, ay - cy, sign)) return false;

    const double az = mesh.at(face, 2, 0);
    depth = (az - depthOrigin) + (ca / area) * (mesh.at(face, 2, 1) - az)
                               + (ab / area) * (mesh.at(face, 2, 2) - az);
    return true;
}

static void correctAmbiguousRays(py::array_t<int>& grid, const std::vector<std::pair<int, int>>& rays)
{
    auto cells = grid.mutable_unchecked<3>();
    for (const auto& ray : rays) {
        const py::ssize_t x = ray.second;
        const py::ssize_t y = ray.first;
        const auto firstX = std::max<py::ssize_t>(0, x - 1);
        const auto lastX = std::min(cells.shape(0) - 1, x + 1);
        const auto firstY = std::max<py::ssize_t>(0, y - 1);
        const auto lastY = std::min(cells.shape(1) - 1, y + 1);
        for (py::ssize_t z = 0; z < cells.shape(2); ++z) {
            // Neighbors outside the grid contribute zero.
            int neighbors = -cells(x, y, z);
            for (auto i = firstX; i <= lastX; ++i)
                for (auto j = firstY; j <= lastY; ++j)
                    neighbors += cells(i, j, z);
            if (neighbors >= 4)
                cells(x, y, z) = 1;
        }
    }
}

Voxel::Voxel() :nnod(0), nele(0){
	initSize(0, 0, 0);
}
Voxel::Voxel(int X, int Y, int Z) : nnod(0), nele(0){
	initSize(X, Y, Z);
}

void Voxel::initSize(int x, int y, int z)
{
	NX = x;
	NY = y;
	NZ = z;
}

py::array_t<int> Voxel::VOXELISE(std::string filename, std::string raydirection, bool parallel, py::object bounds)
{
#if PYPRINT
	py::print("recieved mesh data form C++ stl-reader");
#endif // PYPRINTs
	py::array_t<double> meshXYZ = Read_stl(filename).attr("pop")(0);
	return VOXELISE(meshXYZ, raydirection, parallel, bounds);
}

py::array_t<int> Voxel::VOXELISE(py::array_t<double> mesh, std::string raydirection, bool parallel, py::object bounds)
{
	
	if (NX < 1 || NY < 1 || NZ < 1)
        throw py::value_error("Grid dimensions must be positive");
    if (raydirection.empty() || raydirection.find_first_not_of("xyz") != std::string::npos ||
        raydirection.size() != std::set<char>(raydirection.begin(), raydirection.end()).size())
        throw py::value_error("ray must contain distinct axes from xyz");
    if (mesh.ndim() != 3 || mesh.shape(1) != 3 || mesh.shape(2) != 3 || mesh.size() == 0)
        throw py::value_error("Mesh must contain finite triangles");
    py::array_t<double> meshXYZ = mesh;
	auto local = py::dict();
	// IDENTIFY THE MIN AND MAX X,Y,Z COORDINATES OF THE POLYGON MESH
	py::ssize_t N = meshXYZ.shape(0);
	//double meshXmin, meshYmin, meshZmin, meshXmax, meshYmax;
	__meshXmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 0, py::slice(0, 3, 1))].attr("min")().cast<double>();
	__meshXmax = meshXYZ[py::make_tuple(py::slice(0, N, 1), 0, py::slice(0, 3, 1))].attr("max")().cast<double>();
	__meshYmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 1, py::slice(0, 3, 1))].attr("min")().cast<double>();
	__meshYmax = meshXYZ[py::make_tuple(py::slice(0, N, 1), 1, py::slice(0, 3, 1))].attr("max")().cast<double>();
	__meshZmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 2, py::slice(0, 3, 1))].attr("min")().cast<double>();
	__meshZmax = meshXYZ[py::make_tuple(py::slice(0, N, 1), 2, py::slice(0, 3, 1))].attr("max")().cast<double>();

    for (double limit : {__meshXmin, __meshXmax, __meshYmin, __meshYmax, __meshZmin, __meshZmax})
        if (!std::isfinite(limit)) throw py::value_error("Mesh must contain finite triangles");

	if (!bounds.is_none()) {
		auto box = py::array_t<double>::ensure(bounds);
		if (!box || box.ndim() != 2 || box.shape(0) != 2 || box.shape(1) != 3)
			throw py::value_error("Bounding box must be a 2x3 array of min/max coordinates");
		double modelMin[] = {__meshXmin, __meshYmin, __meshZmin};
		double modelMax[] = {__meshXmax, __meshYmax, __meshZmax};
		for (int axis = 0; axis < 3; ++axis) {
			if (!std::isfinite(box.at(0, axis)) || !std::isfinite(box.at(1, axis)) ||
				box.at(0, axis) >= box.at(1, axis) || box.at(0, axis) > modelMin[axis] || box.at(1, axis) < modelMax[axis])
				throw py::value_error("Bounding box must fully contain the mesh and have positive finite sizes");
		}
		__meshXmin = box.at(0, 0); __meshYmin = box.at(0, 1); __meshZmin = box.at(0, 2);
		__meshXmax = box.at(1, 0); __meshYmax = box.at(1, 1); __meshZmax = box.at(1, 2);
	}
    if (__meshXmin >= __meshXmax || __meshYmin >= __meshYmax || __meshZmin >= __meshZmax)
        throw py::value_error("Grid must have positive extent on every axis");
    // Explicit box coordinates use the same cell centers as the VTK/VGM geometry.
	double extra = bounds.is_none() ? 0.5 : 0.0;
	dx = (__meshXmax - __meshXmin) / (NX + extra);
	dy = (__meshYmax - __meshYmin) / (NY + extra);
	dz = (__meshZmax - __meshZmin) / (NZ + extra);

    // Always reserve one boundary sample at either end for the ray correction pass.
    auto paddedAxis = [](double lo, double hi, double spacing, int count) {
        py::array_t<double> coords(count + 2);
        auto data = coords.mutable_unchecked<1>();
        data(0) = lo;
        for (int i = 0; i < count; ++i)
            data(i + 1) = lo + (i + 0.5) * spacing;
        data(count + 1) = hi;
        return coords;
    };
    gridCOx = paddedAxis(__meshXmin, __meshXmax, dx, NX);
    gridCOy = paddedAxis(__meshYmin, __meshYmax, dy, NY);
    gridCOz = paddedAxis(__meshZmin, __meshZmax, dz, NZ);

    // VOXELISE USING THE USER DEFINED RAY DIRECTION
	//======================================================

	// Count the number of voxels in each direction :
	size_t voxcountX = gridCOx.size();
	size_t voxcountY = gridCOy.size();
	size_t voxcountZ = gridCOz.size();
	size_t raysize = raydirection.size();
	// Prepare logical array to hold the voxelised data :
	py::array_t<int> gridOUTPUT = py::array_t<int>(voxcountX*voxcountY*voxcountZ*raysize).attr("reshape")(std::make_tuple(voxcountX,voxcountY,voxcountZ,raysize));
	setConstValue(gridOUTPUT, 0);
#ifdef PYPRINT
	py::print("gridOUTPUT Init: ", "(",gridOUTPUT.shape(0), gridOUTPUT.shape(1), gridOUTPUT.shape(2), gridOUTPUT.shape(3), ")", gridOUTPUT.attr("sum")());
#endif // PYPRINT

	int countdirections = 0;
	if (raydirection.find("x") + 1) {
		auto slice = py::make_tuple(py::slice(0, N, 1), py::make_tuple(1, 2, 0), py::slice(0, 3, 1));
		py::array_t<int> rayX;
		rayX = _VOXELISE(gridCOy, gridCOz, gridCOx, meshXYZ[slice].cast<py::array_t<double>>(), parallel);
		gridOUTPUT[py::make_tuple(py::slice(0, voxcountX, 1),
			py::slice(0, voxcountY, 1),
			py::slice(0, voxcountZ, 1),
			countdirections)] = rayX.attr("transpose")(py::make_tuple(2, 0, 1));
		countdirections = countdirections + 1;
#ifdef PYPRINT
		py::print("gridOUTPUT x: ", "(",gridOUTPUT.shape(0), gridOUTPUT.shape(1), gridOUTPUT.shape(2), gridOUTPUT.shape(3), ")", gridOUTPUT.attr("sum")());
#endif // PYPRINT
	}
	if (raydirection.find("y") + 1) {
		auto slice = py::make_tuple(py::slice(0, N, 1), py::make_tuple(2, 0, 1), py::slice(0, 3, 1));
		py::array_t<int> rayY;
		rayY = _VOXELISE(gridCOz, gridCOx, gridCOy, meshXYZ[slice].cast<py::array_t<double>>(), parallel);
		gridOUTPUT[py::make_tuple(py::slice(0, voxcountX, 1),
			py::slice(0, voxcountY, 1),
			py::slice(0, voxcountZ, 1),
			countdirections)] = rayY.attr("transpose")(py::make_tuple(1, 2, 0));
		countdirections = countdirections + 1;
#ifdef PYPRINT
		py::print("gridOUTPUT y: ", "(", gridOUTPUT.shape(0), gridOUTPUT.shape(1), gridOUTPUT.shape(2), gridOUTPUT.shape(3), ")", gridOUTPUT.attr("sum")());
#endif // PYPRINT
	}
	if (raydirection.find("z") + 1) {
		py::array_t<int> rayZ;
		rayZ = _VOXELISE(gridCOx, gridCOy, gridCOz, meshXYZ, parallel);
		gridOUTPUT[py::make_tuple(py::slice(0, voxcountX, 1),
			py::slice(0, voxcountY, 1),
			py::slice(0, voxcountZ, 1),
			countdirections)] = rayZ;
		countdirections = countdirections + 1;
#ifdef PYPRINT
		py::print("gridOUTPUT z: ", "(", gridOUTPUT.shape(0), gridOUTPUT.shape(1), gridOUTPUT.shape(2), gridOUTPUT.shape(3), ")", gridOUTPUT.attr("sum")());
#endif // PYPRINT
	}
	// Combine the results of each ray - tracing direction :
	if (raydirection.size() > 1) {
		local["gridOUT"] = gridOUTPUT.attr("sum")("axis"_a = 3);
		local["raySize"] = (raydirection.size() + 1) / 2;
		gridOUTPUT = py::eval("gridOUT >= raySize", local);
	}

	// RETURN THE OUTPUT GRID TO THE SIZE REQUIRED BY THE USER (IF IT WAS CHANGED EARLIER)
	//======================================================
    auto xs = py::slice(1, voxcountX - 1, 1);
    auto ys = py::slice(1, voxcountY - 1, 1);
    auto zs = py::slice(1, voxcountZ - 1, 1);
    gridOUTPUT = gridOUTPUT[py::make_tuple(xs, ys, zs)].cast<py::array_t<int>>();
    gridCOx = gridCOx[xs].cast<py::array_t<double>>();
    gridCOy = gridCOy[ys].cast<py::array_t<double>>();
    gridCOz = gridCOz[zs].cast<py::array_t<double>>();
#ifdef PYPRINT
	py::print("voxelgrid sum: ", "(", gridOUTPUT.shape(0), gridOUTPUT.shape(1), gridOUTPUT.shape(2), ")", gridOUTPUT.attr("sum")());
#endif // PYPRINT
	voxelgrid = gridOUTPUT;
	return voxelgrid;
}


py::array_t<int> Voxel::_VOXELISE(py::array_t<double> gx, py::array_t<double> gy, py::array_t<double> gz, py::array_t<double> meshXYZ, bool parallel)
{
	// get_eigen_array from numpy ndarray
	RowArrayX<double> gridCOx = toRowArray(gx);
	RowArrayX<double> gridCOy = toRowArray(gy);
	RowArrayX<double> gridCOz = toRowArray(gz);
	// Count the number of voxels in each direction :
	py::ssize_t voxcountX = gridCOx.size();
	py::ssize_t voxcountY = gridCOy.size();
	py::ssize_t voxcountZ = gridCOz.size();
	// Prepare logical array to hold the voxelised data :
	py::array_t<int> gridOUTPUT = py::array_t<int>(voxcountX * voxcountY * voxcountZ).attr("reshape")(std::make_tuple(voxcountX, voxcountY, voxcountZ));
	setConstValue(gridOUTPUT, (int)0);

	py::ssize_t N = meshXYZ.shape(0);
	double meshXmin, meshYmin, meshZmin, meshXmax, meshYmax;
	meshXmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 0, py::slice(0, 3, 1))].attr("min")().cast<double>();
	meshXmax = meshXYZ[py::make_tuple(py::slice(0, N, 1), 0, py::slice(0, 3, 1))].attr("max")().cast<double>();
	meshYmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 1, py::slice(0, 3, 1))].attr("min")().cast<double>();
	meshYmax = meshXYZ[py::make_tuple(py::slice(0, N, 1), 1, py::slice(0, 3, 1))].attr("max")().cast<double>();
	meshZmin = meshXYZ[py::make_tuple(py::slice(0, N, 1), 2, py::slice(0, 3, 1))].attr("min")().cast<double>();

	// Grid samples and hits use the same local depth, independent of world position.
	gridCOz -= meshZmin;

	// Identify the min and max x, y coordinates(pixels) of the mesh :
	py::ssize_t meshXminp, meshXmaxp, meshYminp, meshYmaxp, temp, row;
	RowArrayX<double> gxmin = (gridCOx - meshXmin).abs();
	RowArrayX<double> gxmax = (gridCOx - meshXmax).abs();
	RowArrayX<double> gymin = (gridCOy - meshYmin).abs();
	RowArrayX<double> gymax = (gridCOy - meshYmax).abs();
	//find where gxmin == gxmin.min()
	gxmin.minCoeff(&row, &meshXminp);
	gxmax.minCoeff(&row, &meshXmaxp);
	gymin.minCoeff(&row, &meshYminp);
	gymax.minCoeff(&row, &meshYmaxp);

	// Make sure min < max for the mesh coordinates :
	if (meshXminp > meshXmaxp) {
		temp = meshXminp;
		meshXminp = meshXmaxp;
		meshXmaxp = temp;
	}
	if (meshYminp > meshYmaxp) {
		temp = meshYminp;
		meshYminp = meshYmaxp;
		meshYmaxp = temp;
	}
	// Identify the min and max x, y, z coordinates of each facet :
	py::array_t<double> meshXYZmin = meshXYZ.attr("min")("axis"_a = 2);
	py::array_t<double> meshXYZmax = meshXYZ.attr("max")("axis"_a = 2);

	// VOXELISE THE MESH
	//======================================================

	std::vector<std::pair<int, int>> correctionLIST; // (row, column)
	//The mesh will be voxelised by passing rays in the z - direction through each x, y pixel, 
#pragma omp parallel for if(parallel) shared(correctionLIST)
	for (int loopY = meshYminp; loopY < meshYmaxp + 1; loopY++) {
		// - 1a - Find which mesh facets could possibly be crossed by the ray:
		std::vector<int> possibleCROSSLISTy;
		for (int i = 0; i < meshXYZmin.shape(0); i++) {
			if ((meshXYZmin.mutable_at(i, 1) <= gridCOy(loopY)) && (meshXYZmax.mutable_at(i, 1) >= gridCOy(loopY)))
				possibleCROSSLISTy.push_back(i);
		}

		for (int loopX = meshXminp; loopX < meshXmaxp + 1; loopX++) {
			// - 1b - Find which mesh facets could possibly be crossed by the ray:
			std::vector<int> possibleCROSSLIST;
			for (int j = 0; j < possibleCROSSLISTy.size(); j++) {
				if ((meshXYZmin.mutable_at(possibleCROSSLISTy.at(j), 0) <= gridCOx(loopX)) && (meshXYZmax.mutable_at(possibleCROSSLISTy.at(j), 0) >= gridCOx(loopX)))
					possibleCROSSLIST.push_back(possibleCROSSLISTy.at(j));
			}

			std::vector<double> hits;
			for (int face : possibleCROSSLIST) {
				double depth;
				if (rayIntersectionDepth(meshXYZ, face, gridCOx(loopX), gridCOy(loopY), meshZmin, depth))
					hits.push_back(depth);
			}
			std::sort(hits.begin(), hits.end());
			if (hits.size() % 2 != 0) {
#pragma omp critical
				{
					correctionLIST.emplace_back(loopY, loopX);
				}
				continue;
			}
			for (size_t index = 0; index < hits.size(); index += 2) {
				for (py::ssize_t z = 0; z < voxcountZ; ++z) {
					if (hits[index] < gridCOz(z) && gridCOz(z) < hits[index + 1])
						gridOUTPUT.mutable_at(loopX, loopY, z) = 1;
				}
			}

		}


	}
	if (parallel) std::sort(correctionLIST.begin(), correctionLIST.end());
	correctAmbiguousRays(gridOUTPUT, correctionLIST);
	return gridOUTPUT;
}

bool Voxel::gen_vox_info() {
//	// Nodes sequence in one element
//	//    5 __________ 8
//	//    /          /|       z
//	//   /_________ / |       |
//	// 6|          |7 |       |____ y
//	//  |          |  |      /
//	//  |  1       |  |4    /
//	//  |          | /    x
//	//  |__________|/
//	// 2           3
#ifdef PYPRINT
	py::print("gen_vox_info start");
#endif // PYPRINT

	if (voxelgrid.size() < 1) {
		py::print("voxelgrid is not generated, run Voxel.VOXELISE first !!!");
		return 0;
	}
	py::array_t<int> ele_vox = voxelgrid.attr("reshape")(NX, NY, NZ).attr("transpose")(py::make_tuple(2, 1, 0));
	size_t NNX = ele_vox.shape(0);
	size_t NNY = ele_vox.shape(1);
	size_t NNZ = ele_vox.shape(2);
	nele = ele_vox.attr("sum")().cast<py::ssize_t>();
	py::array_t<int> nod_vox = py::array_t<int>((1 + NNX) * (1 + NNY) * (1 + NNZ)).attr("reshape")(std::make_tuple(1 + NNX, 1 + NNY, 1 + NNZ));
	py::array_t<int> nod_order = py::array_t<int>((1 + NNX) * (1 + NNY) * (1 + NNZ)).attr("reshape")(std::make_tuple(1 + NNX, 1 + NNY, 1 + NNZ));
	py::array_t<int> ele_nod_global = py::array_t<int>(NNX * NNY * NNZ * 8).attr("reshape")(std::make_tuple(NNX * NNY * NNZ, 8));
	setConstValue(nod_vox, 0);
	setConstValue(nod_order, 0);
	setConstValue(ele_nod_global, 0);
	
	Array<int, 8, 3, RowMajor> cube,cube_g;
	cube << 0, 0, 0,
		1, 0, 0,
		1, 1, 0,
		0, 1, 0,
		0, 0, 1,
		1, 0, 1,
		1, 1, 1,
		0, 1, 1;
	cube_g << 1, 1, 1,
		1, 0, 1,
		1, 0, 0,
		1, 1, 0,
		0, 1, 1,
		0, 0, 1,
		0, 0, 0,
		0, 1, 0;
	for (int i = 0; i < 8; i++)
	{
		nod_vox[py::make_tuple(py::slice(cube(i, 0), cube(i, 0) + NNX, 1), py::slice(cube(i, 1), cube(i, 1) + NNY, 1), py::slice(cube(i, 2), cube(i, 2) + NNZ, 1))]
			= nod_vox[py::make_tuple(py::slice(cube(i, 0), cube(i, 0) + NNX, 1), py::slice(cube(i, 1), cube(i, 1) + NNY, 1), py::slice(cube(i, 2), cube(i, 2) + NNZ, 1))].cast<py::array_t<int>>() + ele_vox;
	}

	// Generate the node matrix with global order
	int* ptr1 = (int*)nod_vox.request().ptr;
	int* ptr2 = (int*)nod_order.request().ptr;
	int order = 0;
	for (int i = 0; i < nod_vox.size(); i++)
		if (ptr1[i] > 0) { 
			ptr1[i] = 1; 
			ptr2[i] = order; 
			order++;
		}
	nnod = nod_vox.attr("sum")().cast<py::ssize_t>();

	// Loop all elementsand record the nodes order
	for (int i = 0; i < 8; i++)
	{
		ele_nod_global[py::make_tuple(py::slice(0, NNX*NNY*NNZ, 1), i)]
			= nod_order[py::make_tuple(py::slice(cube_g(i, 0), cube_g(i, 0) + NNX, 1), py::slice(cube_g(i, 1), cube_g(i, 1) + NNY, 1), py::slice(cube_g(i, 2), cube_g(i, 2) + NNZ, 1))].attr("flatten")();
	}
#ifdef PYPRINT
	py::print("nele", nele, "nnod", nnod);
#endif // PYPRINT
	ele_nod = py::array_t<int>(nele * 8).attr("reshape")(std::make_tuple(nele, 8));
	//ele_nod = ele_nod_global[ele_vox.attr("flatten")(), 0].cast<py::array_t<int>>();
	ele_vox = ele_vox.attr("flatten")().cast<py::array_t<int>>();
	order = 0;
	for (int i = 0; i < ele_vox.size(); i++)
		if (ele_vox.at(i) > 0) {
			ele_nod.mutable_at(order, 0) = ele_nod_global.mutable_at(i, 0);
			ele_nod.mutable_at(order, 1) = ele_nod_global.mutable_at(i, 1);
			ele_nod.mutable_at(order, 2) = ele_nod_global.mutable_at(i, 2);
			ele_nod.mutable_at(order, 3) = ele_nod_global.mutable_at(i, 3);
			ele_nod.mutable_at(order, 4) = ele_nod_global.mutable_at(i, 4);
			ele_nod.mutable_at(order, 5) = ele_nod_global.mutable_at(i, 5);
			ele_nod.mutable_at(order, 6) = ele_nod_global.mutable_at(i, 6);
			ele_nod.mutable_at(order, 7) = ele_nod_global.mutable_at(i, 7);
			order++;
		}

	nod_coor = py::array_t<int>(nnod * 3).attr("reshape")(std::make_tuple(nnod, 3));
	nod_coor_abs = py::array_t<double>(nnod * 3).attr("reshape")(std::make_tuple(nnod, 3));
	setConstValue(nod_coor, 0);
	setConstValue(nod_coor_abs, 0.0);
	order = 0;
	for (int k=0; k < NNX+1; k++)
		for (int j = 0; j < NNY + 1; j++)
			for (int i = 0; i < NNZ + 1; i++)
				if (nod_vox.mutable_at(k, j, i) > 0) {
					nod_coor.mutable_at(order, 0) = i;
					nod_coor.mutable_at(order, 1) = j;
					nod_coor.mutable_at(order, 2) = k;
					order++;
				}

	
	RowVectorXd lx = RowVectorXd::LinSpaced(NX + 1, __meshXmin, __meshXmin + dx * NX);
	RowVectorXd ly = RowVectorXd::LinSpaced(NY + 1, __meshYmin, __meshYmin + dy * NY);
	RowVectorXd lz = RowVectorXd::LinSpaced(NZ + 1, __meshZmin, __meshZmin + dz * NZ);

#pragma omp parallel for
	for (int i = 0; i < nnod; i++) {
		nod_coor_abs.mutable_at(i, 0) = lx(nod_coor.mutable_at(i, 0));
		nod_coor_abs.mutable_at(i, 1) = ly(nod_coor.mutable_at(i, 1));
		nod_coor_abs.mutable_at(i, 2) = lz(nod_coor.mutable_at(i, 2));
	}

	//nod_coor_abs[py::slice(0, nnod, 1), 0] = lx[nod_coor[py::slice(0, nnod, 1), 0]];
#ifdef PYPRINT
	py::print("gen_vox_info finished");
#endif // PYPRINT
	return 1;
}


void Voxel::save_mesh(std::string FILENAME)
{
	size_t pos = FILENAME.find_last_of(".");
	std::string exp = FILENAME.substr(pos);
	if(exp == ".inp")
		write_inp(FILENAME, 12, nod_coor_abs, ele_nod);
	else if (exp == ".vtk")
		write_vtk(FILENAME, 12, nod_coor_abs, ele_nod);
	else if (exp == ".vtu")
		write_vtu(FILENAME, 12, nod_coor_abs, ele_nod);
}

