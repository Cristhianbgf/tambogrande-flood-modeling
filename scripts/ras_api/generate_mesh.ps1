# Generate the computational mesh of a 2D flow area in a HEC-RAS geometry HDF with RasMapperLib.
# Run with Windows PowerShell 5.1 (RasMapperLib targets .NET Framework 4.7.2).
#   generate_mesh.ps1 <HEC-RAS folder> <geometry .g01.hdf> <perimeter .shp> <cell size> <area name>
param([string]$install, [string]$geom, [string]$perimeter, [float]$cell, [string]$name)
$ErrorActionPreference = 'Stop'
[Environment]::CurrentDirectory = $install
$env:PATH = "$install;$install\bin64;$install\x64;" + $env:PATH
foreach ($d in 'Utility.Core.dll', 'Geospatial.Core.dll', 'Geospatial.GDALAssist.dll', 'H5Assist.dll', 'RasMapperLib.dll') {
  [void][Reflection.Assembly]::LoadFrom("$install\$d")
}
[Geospatial.GDALAssist.GDALSetup]::InitializeMultiplatform("$install\GDAL")
$c = New-Object RasMapperLib.Scripting.GenerateMeshCommand
$c.GeometryFilename = $geom
$c.PerimeterFilename = $perimeter
$c.CellSize = $cell
$c.MeshName = $name
$c.MinFaceLengthRatio = 0.05
$m = $c.GetType().GetMethod('ExecuteInternal', [Reflection.BindingFlags]'NonPublic,Public,Instance')
try {
  $r = $m.Invoke($c, @([Utility.Progress.ProgressReporter]::ConsoleWrite()))
  "result: $r"
} catch {
  $_.Exception.InnerException.ToString()
  exit 1
}
