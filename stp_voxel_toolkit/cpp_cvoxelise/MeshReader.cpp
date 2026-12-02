#include <filesystem>
#include <cstdint>
#include "MeshReader.h"


std::string& trim(std::string& str)
{
    if (str.empty())
        return str;

    str.erase(0, str.find_first_not_of(" \t\f\v\n\r"));
    str.erase(str.find_last_not_of(" \t\f\v\n\r") + 1);
    return str;
}

py::list Read_stl(std::string filename)
{
    stlInfo myinfo;
    py::list result;
    myinfo.stlFILENAME = filename;
    myinfo.stlFORMAT = stlGetFormat(myinfo.stlFILENAME);
    if (myinfo.stlFORMAT == "ascii")
        READ_stlascii(&myinfo);
    else
        READ_stlbinary(&myinfo);

    result.append(myinfo.coordVERTEXS);
    result.append(myinfo.coordNORMALS);
    result.append(myinfo.stlNAME);
    return result;
}

std::string stlGetFormat(std::string filename)
{
    std::ifstream fid(std::filesystem::u8path(filename), std::ios::binary | std::ios::ate);
    if (!fid) throw std::runtime_error("Cannot open STL: " + filename);
    const auto size = fid.tellg();
    uint32_t count = 0;
    fid.seekg(80);
    if (fid.read(reinterpret_cast<char*>(&count), sizeof(count)) &&
        size == std::streamoff(84 + uint64_t(count) * 50)) return "binary";
    return "ascii";
}


void READ_stlascii(stlInfo* info)
{
    std::ifstream fid;
    std::string line, trimline;
    size_t facetcount = 0;
    std::vector<std::string> strNORMALS, strVERTEXS;

    fid.open(std::filesystem::u8path(info->stlFILENAME), std::ios::in);
    // Read the STL name
    std::getline(fid, line);
    trimline = trim(line);
    if (trimline.size() >= 7)
        info->stlNAME = trimline.substr(6);
    else info->stlNAME = "unnamed_object";

    while (std::getline(fid, line))
    {
        trimline = trim(line);
        if (trimline.rfind("facet normal", 0) == 0)
        {
            facetcount += 1;
            strNORMALS.push_back(trimline);
        }
        if (trimline.rfind("vertex", 0) == 0)
            strVERTEXS.push_back(trimline);
    }

    fid.close();
    if (!facetcount || strVERTEXS.size() != facetcount * 3)
        throw py::value_error("STL must contain three vertices per facet");

    info->coordNORMALS = py::array_t<double>(facetcount * 3).attr("reshape")(std::make_tuple(facetcount, 3));
    info->coordVERTEXS = py::array_t<double>(facetcount * 9).attr("reshape")(std::make_tuple(facetcount, 3, 3));
    for (size_t face = 0; face < facetcount; ++face) {
        std::istringstream normal(strNORMALS[face].substr(12));
        for (int axis = 0; axis < 3; ++axis)
            if (!(normal >> info->coordNORMALS.mutable_at(face, axis)))
                throw py::value_error("Invalid STL facet normal");
        for (int corner = 0; corner < 3; ++corner) {
            std::istringstream vertex(strVERTEXS[3 * face + corner].substr(6));
            for (int axis = 0; axis < 3; ++axis)
                if (!(vertex >> info->coordVERTEXS.mutable_at(face, axis, corner)))
                    throw py::value_error("Invalid STL vertex coordinates");
        }
    }
}

void READ_stlbinary(stlInfo *info)
{
    std::ifstream fid;
    std::string line;
    size_t facetcount = 0;

    fid.open(std::filesystem::u8path(info->stlFILENAME), std::ios::in | std::ios::binary);
    fid.seekg(80, std::ios::beg);              //go to the last 4 bytes of the header
    fid.read(reinterpret_cast<char*>(&facetcount), sizeof(int)); // Read the number of facets
    // Initialise arrays into which the STL data will be loaded :
    info->coordNORMALS = py::array_t<double>(facetcount * 3).attr("reshape")(std::make_tuple(facetcount, 3));
    info->coordVERTEXS = py::array_t<double>(facetcount * 9).attr("reshape")(std::make_tuple(facetcount, 3, 3));
    // Read the data for each facet:
    float tempIN[12];
    char temp[2];
    for (size_t loopF = 0; loopF < facetcount; loopF++)
    {
        fid.read(reinterpret_cast<char*>(&tempIN), sizeof(float) *12);// Read the data of each facet: 48 bytes
        // x, y, z components of the facet's normal vector
        info->coordNORMALS.mutable_data(loopF, 0)[0] = tempIN[0];
        info->coordNORMALS.mutable_data(loopF, 1)[0] = tempIN[1];
        info->coordNORMALS.mutable_data(loopF, 2)[0] = tempIN[2];
        // x, y, z coordinates of vertex 1
        info->coordVERTEXS.mutable_data(loopF, 0, 0)[0] = tempIN[3];
        info->coordVERTEXS.mutable_data(loopF, 1, 0)[0] = tempIN[4];
        info->coordVERTEXS.mutable_data(loopF, 2, 0)[0] = tempIN[5];
        // x, y, z coordinates of vertex 2
        info->coordVERTEXS.mutable_data(loopF, 0, 1)[0] = tempIN[6];
        info->coordVERTEXS.mutable_data(loopF, 1, 1)[0] = tempIN[7];
        info->coordVERTEXS.mutable_data(loopF, 2, 1)[0] = tempIN[8];
        // x, y, z coordinates of vertex 3
        info->coordVERTEXS.mutable_data(loopF, 0, 2)[0] = tempIN[9];
        info->coordVERTEXS.mutable_data(loopF, 1, 2)[0] = tempIN[10];
        info->coordVERTEXS.mutable_data(loopF, 2, 2)[0] = tempIN[11];
        fid.read(temp,2);   // Move to the start of the next facet.
    }
    fid.close();
    info->stlNAME = "unnamed_object";
}


