#### Data Preprocessing

### Loading libraries
pkgs <- c("tidyverse", "lubridate", "haven", "readr", "hms", "iglu", "arrow")

to_install <- pkgs[!pkgs %in% installed.packages()[, "Package"]]
if (length(to_install) > 0) {
  install.packages(to_install)
}

lapply(pkgs, library, character.only = TRUE)

### Check required files
rawdata_folder <- "./RawData"
cleaned_folder <- "./CleanedData"

# 1) Check root folder
if (!dir.exists(rawdata_folder)) {
  stop("rawdata_folder does not exist: ", rawdata_folder)
}

# 2) Define required files (use relative paths from rawdata_folder)
required_files <- c(
  # -----------------
  # Anderson_2016
  # -----------------
  "Anderson_2016/Data Tables/VisitInfo.txt",
  "Anderson_2016/Data Tables/CGM.txt",
  "Anderson_2016/Data Tables/AdvEvent.txt",
  "Anderson_2016/Data Tables/Enrollment.txt",
  
  # -----------------
  # Brown_2019
  # -----------------
  "Brown_2019/Data Files/DiabScreening_a.txt",
  "Brown_2019/Data Files/cgm.txt",
  "Brown_2019/Data Files/AdvEvent_a.txt",
  "Brown_2019/Data Files/VisitInfo_a.txt",
  "Brown_2019/Data Files/DiabLocalHbA1c_a.txt",
  "Brown_2019/Data Files/DiabPhysExam_a.txt",
  
  # -----------------
  # CGMacros_2025
  # -----------------
  "CGMacros_2025/bio.csv",
  
  # -----------------
  # Colas_2019
  # -----------------
  "Colas_2019/S1/clinical_data.txt",  # plus multiple csv files under Colas_2019/S1/
  
  # -----------------
  # Hall_2018
  # -----------------
  "Hall_2018/pbio.2005143.s010",
  "Hall_2018/pbio.2005143.s014.db",
  
  # -----------------
  # Lynch_2022 (SAS)
  # -----------------
  "Lynch_2022/Data Tables in SAS/iobp2devicecgm.sas7bdat",
  "Lynch_2022/Data Tables in SAS/iobp2diabscreening.sas7bdat",
  "Lynch_2022/Data Tables in SAS/iobp2ptroster.sas7bdat",
  "Lynch_2022/Data Tables/IOBP2AdvEvent.txt",
  "Lynch_2022/Data Tables in SAS/iobp2visitinfo.sas7bdat",
  "Lynch_2022/Data Tables in SAS/iobp2diabtreatment.sas7bdat",
  
  # -----------------
  # Shah_2019
  # -----------------
  "Shah_2019/NonDiabDeviceCGM.csv",
  "Shah_2019/NonDiabPtRoster.csv",
  "Shah_2019/NonDiabScreening.csv"
)

# 3) Helper to check existence
abs_paths <- file.path(rawdata_folder, required_files)
missing <- required_files[!file.exists(abs_paths)]

# 4) Extra: dataset-specific checks for "folder contains many files"
# Colas_2019 expects multiple csv files under Colas_2019/S1/
colas_dir <- file.path(rawdata_folder, "Colas_2019/S1")
colas_csv_count <- if (dir.exists(colas_dir)) {
  length(list.files(colas_dir, pattern = "\\.csv$", ignore.case = TRUE))
} else {
  0
}
if (colas_csv_count == 0) {
  missing <- c(missing, "Colas_2019/S1/*.csv (no csv files found)")
}

# CGMacros_2025 expects multiple subject folders; check at least one exists
cgmacros_dir <- file.path(rawdata_folder, "CGMacros_2025")
cgmacros_subject_dirs <- if (dir.exists(cgmacros_dir)) {
  list.dirs(cgmacros_dir, recursive = FALSE, full.names = FALSE)
} else {
  character(0)
}
cgmacros_subject_dirs <- cgmacros_subject_dirs[grepl("^CGMacros-\\d+$", cgmacros_subject_dirs)]
if (length(cgmacros_subject_dirs) == 0) {
  missing <- c(missing, "CGMacros_2025/CGMacros-*/ (no subject folders found)")
}

# 5) Stop early if missing anything
if (length(missing) > 0) {
  msg <- paste0(
    "Missing required files/folders under rawdata_folder:\n- ",
    paste(missing, collapse = "\n- "),
    "\n\nPlease place the data at: ", rawdata_folder
  )
  stop(msg, call. = FALSE)
} else {
  message("All required files detected under: ", rawdata_folder)
}

rm(abs_paths, cgmacros_dir, cgmacros_subject_dirs, colas_csv_count,
   colas_dir, missing, required_files)

### Preprocessing by datasets

## Anderson_2016
VisitInfo <- read.table(paste0(rawdata_folder,
                               "/Anderson_2016/Data Tables/VisitInfo.txt"),
                        header = TRUE, sep = "|") |>
  filter(Visit == "Initiation of Pump Run-In") |>
  select(DeidentID, VisitDt)


data = read.table(paste0(rawdata_folder, "/Anderson_2016/Data Tables/CGM.txt"),
                  header = TRUE, sep = "|")
data = data[c(1,5,4)]
colnames(data) = c("id","time","gl")
data$gl = as.numeric(data$gl)
data$"time" = as.POSIXct(data$"time", format="%Y-%m-%d %H:%M:%S")

ae <- read_delim(paste0(rawdata_folder,
                        "./Anderson_2016/Data Tables/AdvEvent.txt"), 
                 delim = "|") |>
  mutate(
    id = as.numeric(RecID),
    begin_time = ymd(AEOnsetDt),
    end_time = ymd(AEResDt),
    end_time = end_time + days(1)
  ) |>
  arrange(id) |>
  select(id, begin_time, end_time)

for (i in 1:nrow(ae)) {
  if (is.na(ae$end_time[i])) {
    data <- data |>
      filter(!(id == ae$id[i] & time >= ae$begin_time[i]))
  } else {
    data <- data |>
      filter(!(id == ae$id[i] & time >= ae$begin_time[i] & time <= ae$end_time[i]))
  }
}

data$gl = ifelse(data$gl < 40, 40, data$gl)
data$gl = ifelse(data$gl > 400, 400, data$gl)

data <- data |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup()

data <- data |>
  filter(diff > 2.5 | diff == -1)

data <- data |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

anderson <- data |>
  left_join(VisitInfo, by = c("id" = "DeidentID")) |>
  filter(time < VisitDt) |>
  select(-VisitDt)

anderson_demo <- read.delim(paste0(rawdata_folder,
                                   "/Anderson_2016/Data Tables/Enrollment.txt"),
                            sep = "|", header = TRUE,
                            stringsAsFactors = FALSE) |>
  select(DeidentID, Gender, Ethnicity, Race, Age.at.Enrollment, HbA1CTest,
         Weight, Height) |>
  rename(PtID = DeidentID, HbA1c = HbA1CTest, Age = Age.at.Enrollment) |>
  mutate(DM = "T1D")

rm(ae, clc_pump, data, VisitInfo)

## Broll_2021
broll <- iglu::example_data_5_subject

broll <- broll |>
  mutate(id = as.numeric(sub("Subject ", "", id))) |>
  arrange(id, time)

broll <- broll |>
  group_by(id) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

broll_demo <- tibble(
  PtID = 1:5,
  DM = "T2D"
)


## Brown_2019
adult_id <- read.table(paste0(rawdata_folder,
                              "/Brown_2019/Data Files/DiabScreening_a.txt"),
                       sep = "|", header = TRUE, fill = TRUE,
                       fileEncoding = "UTF-16LE", stringsAsFactors = FALSE,
                       na.strings = "") |>
  filter(AgeAtEnrollment >= 18) |>
  pull(PtID)

data <- read_delim(paste0(rawdata_folder,
                          "/Brown_2019/Data Files/cgm.txt"), delim = "|") |>
  filter(PtID %in% adult_id) |>
  mutate(
    id = PtID,
    time = as.POSIXct(dmy_hms(DataDtTm), format = "%Y-%m-%d %H:%M:%S"),
    gl = as.numeric(CGM)
  ) |>
  filter(!is.na(time)) |>
  arrange(id, time) |>
  select(id, time, gl) |>
  mutate(gl = ifelse(gl < 40, 40, gl),
         gl = ifelse(gl > 400, 400, gl))

ae <- read.table(paste0(rawdata_folder,
                        "/Brown_2019/Data Files/AdvEvent_a.txt"),
                 sep = "|", header = TRUE, fill = TRUE,
                 fileEncoding = "UTF-16LE", stringsAsFactors = FALSE,
                 na.strings = "") |>
  mutate(
    id = PtID,
    begin_time = ymd_hms(AEOnsetDt),
    end_time = ymd_hms(AEResDt),
    end_time = end_time + days(1)
  ) |>
  arrange(id) |>
  select(id, begin_time, end_time)

for (i in 1:nrow(ae)){
  if (is.na(ae$end_time[i])) {
    data <- data |>
      filter(!(id == ae$id[i] & time >= ae$begin_time[i]))
  } else {
    data <- data |>
      filter(!(id == ae$id[i]
               & time >= ae$begin_time[i]
               & time <= ae$end_time[i]))
  }
}

data <- data |>
  group_by(id) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

clc_pump <- read.table(paste0(rawdata_folder,
                              "/Brown_2019/Data Files/DiabScreening_a.txt"),
                       sep = "|", header = TRUE, fill = TRUE,
                       fileEncoding = "UTF-16LE", stringsAsFactors = FALSE,
                       na.strings = "") |>
  filter(PumpType %in% c("Medtronic 670G", "MiniMed 670G",
                         "Tandem t:slim X2")) |>
  pull(PtID)

VisitInfo <- read.table(paste0(rawdata_folder,
                               "./Brown_2019/Data Files/VisitInfo_a.txt"),
                        sep = "|", header = TRUE, fill = TRUE,
                        fileEncoding = "UTF-16LE", stringsAsFactors = FALSE,
                        na.strings = "") |>
  filter(Visit == "Randomization") |>
  select(PtID, VisitDt)

brown <- data |>
  left_join(VisitInfo, by = c("id" = "PtID")) |>
  filter(time < VisitDt) |>
  filter(! (id %in% clc_pump)) |>
  select(-VisitDt)

Brown_hba1c <- read.delim(paste0(rawdata_folder,
                                 "/Brown_2019/Data Files/DiabLocalHbA1c_a.txt"),
                          sep = "|", header = TRUE, stringsAsFactors = FALSE,
                          fileEncoding = "UTF-16LE") |>
  filter(Visit == "Screening") |>
  select(PtID, HbA1cTestRes) |>
  rename(HbA1c = HbA1cTestRes)

Brown_height_weight <- read.delim(
  paste0(rawdata_folder,
         "/Brown_2019/Data Files/DiabPhysExam_a.txt"),
  sep = "|", header = TRUE, stringsAsFactors = FALSE,
  fileEncoding = "UTF-16LE") |>
  select(PtID, Weight, WeightUnits, Height, HeightUnits) |>
  mutate(
    Weight = ifelse(WeightUnits == "kg", Weight, Weight * 0.453592),
    Height = ifelse(HeightUnits == "cm", Height, Height * 2.54)
  ) |>
  select(-WeightUnits, -HeightUnits)

brown_demo <- read.delim(paste0(rawdata_folder,
                                "/Brown_2019/Data Files/DiabScreening_a.txt"),
                         sep = "|", header = TRUE, stringsAsFactors = FALSE,
                         fileEncoding = "UTF-16LE") |>
  select(PtID, Gender, Ethnicity, Race, AgeAtEnrollment) |>
  rename(Age = AgeAtEnrollment) |>
  left_join(Brown_hba1c, by = "PtID") |>
  left_join(Brown_height_weight, by = "PtID") |>
  mutate(DM = "T1D")

rm(ae, data, VisitInfo, adult_id, clc_pump, Brown_height_weight, Brown_hba1c)

## CGMacros_2025
folder <- paste0(rawdata_folder, "/CGMacros_2025/")

file_list <- c("CGMacros-001", "CGMacros-002", "CGMacros-003", "CGMacros-004",
               "CGMacros-005", "CGMacros-006", "CGMacros-007", "CGMacros-008",
               "CGMacros-009", "CGMacros-010", "CGMacros-011", "CGMacros-012",
               "CGMacros-013", "CGMacros-014", "CGMacros-015", "CGMacros-016",
               "CGMacros-017", "CGMacros-018", "CGMacros-019", "CGMacros-020",
               "CGMacros-021", "CGMacros-022", "CGMacros-023", "CGMacros-026", 
               "CGMacros-027", "CGMacros-028", "CGMacros-029", "CGMacros-030",
               "CGMacros-031", "CGMacros-032", "CGMacros-033", "CGMacros-034",
               "CGMacros-035", "CGMacros-036", "CGMacros-038", "CGMacros-039",
               "CGMacros-041", "CGMacros-042", "CGMacros-043", "CGMacros-044",
               "CGMacros-045", "CGMacros-046", "CGMacros-047", "CGMacros-048",
               "CGMacros-049")

nfiles = length(file_list)

results <- list()

for (i in 1:nfiles){
  
  data = read_csv(paste0(folder, file_list[i], "/", file_list[i], ".csv"),
                  show_col_types = FALSE)
  data = data |>
    mutate(id = substr(file_list[i], 10, 13) |> as.numeric()) |>
    select(id, time = Timestamp, gl = `Dexcom GL`) |>
    filter(!is.na(gl))
  
  results[[i]] <- data
}

cgmacros <- bind_rows(results)

cgmacros <- cgmacros |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S")) |>
  arrange(id, time)

cgmacros_demo <- read_csv(paste0(rawdata_folder, "/CGMacros_2025/bio.csv")) |>
  select(subject, Age, Gender, `Body weight`, Height, `Self-identify`,
         `A1c PDL (Lab)`) |>
  rename(PtID = subject, Weight = `Body weight`, Ethnicity = `Self-identify`,
         HbA1c = `A1c PDL (Lab)`) |>
  mutate(Weight = Weight * 0.453592,
         Height = Height * 2.54,
         DM = case_when(
           HbA1c >= 6.5 ~ "T2D",
           HbA1c < 6.5 & HbA1c >= 5.7 ~ "Pre-diabetic",
           TRUE ~ "Healthy"
         ))

rm(data, results, file_list, folder, nfiles)

## Colas_2019
file.path <- paste0(rawdata_folder, "/Colas_2019/S1/")
files = list.files(path = file.path, pattern = "csv")

results <- list()

nfiles = length(files)
for (i in 1:nfiles){
  
  data = read.csv(file.path(file.path, files[i]))
  data = data |>
    mutate(
      id = str_split_1(str_split_1(files[i], " +")[2], "\\.")[1]
    ) |>
    select(id, time = hora, gl = glucemia) |>
    mutate(
      id = as.numeric(id),
      time = as_hms(time),
      timediffs = c(0, diff(time, units = "seconds") / 60),
      timediffs_adj = if_else(timediffs < 0, 24 * 60 + timediffs, timediffs)
    )
  
  base_date <- as.POSIXct("2012-01-01 00:00:00", format = "%Y-%m-%d %H:%M:%S")
  base_time <- base_date + data$time[1]
  cu_min <- lubridate::minutes(cumsum(as.integer(data$timediffs_adj)))
  
  data$time = base_time + cu_min
  
  data <- data |>
    select(id, time, gl) |>
    filter(!is.na(gl))
  results[[i]] <- data
}

colas <- bind_rows(results)

colas <- colas |>
  group_by(id) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

colas_demo <- read.table(paste0(rawdata_folder,
                                "/Colas_2019/S1/clinical_data.txt"))
colas_demo <- colas_demo |>
  mutate(PtID = 1:nrow(colas_demo)) |>
  select(PtID, gender, age, BMI, HbA1c, T2DM) |>
  mutate(DM = ifelse(T2DM == "TRUE", "T2D", "Healthy"),
         gender = ifelse(gender == 1, "F", "M")) |>
  rename(Gender = gender, Age = age) |>
  select(PtID, Gender, Age, BMI, HbA1c, DM)

rm(data, results, base_date, base_time, cu_min, file.path, files, nfiles)

## Hall_2018
filename <- paste0(rawdata_folder, "/Hall_2018/pbio.2005143.s010")

dbfile <- paste0(rawdata_folder, "/Hall_2018/pbio.2005143.s014.db")

df = read.table(filename, header = TRUE, sep = "\t")

df = df[c(3,1,2)]

colnames(df) = c("userID","time","gl")

df$gl[df$gl == "Low"] = 40

df$gl = as.numeric(as.character(df$gl))

df$"time" = as.POSIXct(df$time, format="%Y-%m-%d %H:%M:%S")

con <- DBI::dbConnect(RSQLite::SQLite(), dbfile)

raw_covs <- DBI::dbGetQuery(con, "SELECT * FROM clinical")

raw_covs["id"] <- 1:nrow(raw_covs)

DBI::dbDisconnect(con)

df_final <- df |>
  filter(!is.na(time), !is.na(gl)) |>
  group_by(userID) |>
  arrange(time) |>
  ungroup() |>
  select(userID, time, gl)

df_final <- df_final |>
  left_join(raw_covs |> select(userID, id), by = "userID") |>
  select(id, time, gl)

hall_demo <- raw_covs |>
  select(id, Age, A1C, Height, Weight, diagnosis) |>
  rename(PtID = id, HbA1c = A1C, DM = diagnosis) |>
  mutate(Weight = ifelse(Weight > 150, Weight * 0.453592, Weight)) |>
  mutate(DM = case_when(
    DM == "diabetic" ~ "T2D",
    DM == "non-diabetic" ~ "Healthy",
    TRUE ~ "Pre-diabetic"
  ))

hall <- df_final |>
  group_by(id) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  filter(diff == -1 | diff > 2.5) |>
  group_by(id) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

rm(con, df, df_final, raw_covs, dbfile, filename)

## Lynch_2022
data <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2devicecgm.sas7bdat")
  )
demo <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2diabscreening.sas7bdat")
)

age <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2ptroster.sas7bdat")
)

adult_id <- age |>
  filter(AgeAsofEnrollDt >= 18) |>
  pull(PtID)

data <- data |>
  select(id = PtID, time = DeviceDtTm, gl = Value, RecordType) |>
  filter(RecordType == "CGM") |>
  filter(id %in% adult_id) |>
  mutate(time = as.POSIXct(time, format = "%m/%d/%Y %I:%M:%S %p"))


data$gl = ifelse(data$gl < 40, 40, data$gl)
data$gl = ifelse(data$gl > 400, 400, data$gl)

ae <- read.table(paste0(rawdata_folder,
                        "/Lynch_2022/Data Tables/IOBP2AdvEvent.txt"),
                 sep = "|", header = TRUE, fill = TRUE) |>
  select(PtID, AEOnsetDt, AEResDt) |>
  mutate(
    id = PtID,
    begin_time = as.POSIXct(AEOnsetDt, format = "%m/%d/%Y"),
    end_time = as.POSIXct(AEResDt, format = "%m/%d/%Y"),
    end_time = end_time + days(1)
  ) |>
  filter(id %in% adult_id) |>
  arrange(id) |>
  select(id, begin_time, end_time)

for (i in 1:nrow(ae)) {
  if (is.na(ae$end_time[i])) {
    data <- data |>
      filter(!(id == ae$id[i] & time >= ae$begin_time[i]))
  } else {
    data <- data |>
      filter(!(id == ae$id[i] & time >= ae$begin_time[i] & time <= ae$end_time[i]))
  }
}

lynch <- data |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  filter(diff == -1 | diff > 2.5) |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S"))

VisitInfo <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2visitinfo.sas7bdat")
  ) |>
  filter(Visit == "Randomization") |>
  select(PtID, VisitDt)

non_HCL <- c(
  "Medtronic 551 (530G)",
  "Medtronic 630G",
  "Medtronic 640G",
  "Medtronic 751 (530G)",
  "Medtronic Paradigm 512",
  "Medtronic Paradigm 723 (Revel)",
  "Tandem t:slim",
  "Tandem t:slim X2"
)

trt <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2diabtreatment.sas7bdat")) |>
  filter(InsModInjections == 1 | PumpType %in% non_HCL) |>
  pull(PtID)

lynch <- lynch |>
  filter(id %in% trt) |>
  left_join(VisitInfo, by = c("id" = "PtID")) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S")) |>
  filter(time < VisitDt) |>
  select(-VisitDt) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S")) |>
  filter(! id %in% c(104, 476))

Lynch_age <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2ptroster.sas7bdat")
  ) |>
  select(PtID, AgeAsofEnrollDt) |>
  rename(Age = AgeAsofEnrollDt)

Lynch_hba1c <- read_sas(
  paste0(rawdata_folder,
         "/Lynch_2022/Data Tables in SAS/iobp2diablocalhba1c.sas7bdat")
  ) |>
  select(PtID, HbA1cTestRes) |>
  rename(HbA1c = HbA1cTestRes)

Lynch_height_weight <- read_sas(
  paste0(rawdata_folder,
  "/Lynch_2022/Data Tables in SAS/iobp2heightweight.sas7bdat")
  ) |>
  filter(Visit == "Randomization") |>
  select(PtID, Weight, WeightUnits, Height, HeightUnits) |>
  mutate(
    Weight = ifelse(WeightUnits == "kg", Weight, Weight * 0.453592),
    Height = ifelse(HeightUnits == "cm", Height, Height * 2.54)
  ) |>
  select(-WeightUnits, -HeightUnits)

lynch_demo <- read_sas(
  paste0(rawdata_folder,
  "/Lynch_2022/Data Tables in SAS/iobp2diabscreening.sas7bdat")
  ) |>
  select(PtID, Sex, Ethnicity, Race) |>
  rename(Gender = Sex) |>
  left_join(Lynch_age, by = "PtID") |>
  left_join(Lynch_hba1c, by = "PtID") |>
  left_join(Lynch_height_weight, by = "PtID") |>
  arrange(PtID) |>
  mutate(DM = "T1D")

rm(ae, age, data, demo, VisitInfo, adult_id, non_HCL, trt)

## Shah_2019
T1DE_CGM <- read_csv(paste0(rawdata_folder,
                            "/Shah_2019/NonDiabDeviceCGM.csv"))

T1DE_Patient<- read_csv(paste0(rawdata_folder,
                               "/Shah_2019/NonDiabPtRoster.csv"))

adult_id <- T1DE_Patient |>
  filter(AgeAsOfEnrollDt >= 18) |>
  pull(PtID)

pseudo_start_date <- as.Date("2017-01-01")

T1DE <- T1DE_CGM |>
  filter(PtID %in% adult_id) |>
  filter(RecordType == "CGM") |>
  mutate(DeviceDate = pseudo_start_date + days(DeviceDtDaysFromEnroll),
         DateTime = as.POSIXct(paste(DeviceDate, DeviceTm),
                               format = "%Y-%m-%d %H:%M:%S")) |>
  select(id = PtID, time = DateTime, gl = Value)

T1DE$gl = ifelse(T1DE$gl < 40, 40, T1DE$gl)
T1DE$gl = ifelse(T1DE$gl > 400, 400, T1DE$gl)

shah <- T1DE |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  filter(diff == -1 | diff > 2.5) |>
  group_by(id) |>
  arrange(time) |>
  mutate(lag = lag(time, 1),
         lag = ifelse(is.na(lag), time + 60, lag),
         diff = as.numeric(difftime(time, lag, units = "mins"))) |>
  ungroup() |>
  select(id, time, gl, diff) |>
  mutate(time = format(time, format = "%Y-%m-%d %H:%M:%S")) |>
  arrange(id, time)

Shah_age <- read_csv(paste0(rawdata_folder,
                            "/Shah_2019/NonDiabPtRoster.csv")) |>
  select(PtID, AgeAsOfEnrollDt)

shah_demo <- read_csv(paste0(rawdata_folder,
                             "/Shah_2019/NonDiabScreening.csv")) |>
  select(PtID, Weight, Height, HbA1c, Gender, Ethnicity, Race) |>
  left_join(Shah_age, by = "PtID") |>
  mutate(DM = "Healthy") |>
  rename(Age = AgeAsOfEnrollDt)

rm(T1DE, T1DE_CGM, T1DE_Patient, adult_id, pseudo_start_date, Shah_age)

### Further data cleaning
## Interpolate short gap
linear_interpolation <- function(data, Timestamp, Glucose) {
  timestamp_sym <- sym(Timestamp)
  glucose_sym <- sym(Glucose)
  
  # Step 1: Round and arrange
  result <- data |>
    mutate(time = round_date(!!timestamp_sym, unit = "5 min")) |>
    select(time, glucose = !!glucose_sym) |>
    group_by(time) |>
    summarize(glucose = mean(glucose, na.rm = TRUE), .groups = "drop") |>
    arrange(time)
  
  # Step 2: Build 5-min grid
  time_seq <- seq(min(result$time), max(result$time), by = "5 min")
  complete_data <- tibble(time = time_seq) |>
    left_join(result, by = "time") |>
    arrange(time)
  
  # Step 3: Linear interpolation (optimized using maxgap = 24 for 120 mins)
  complete_data$glucose_interp <- zoo::na.approx(
    complete_data$glucose,
    x = complete_data$time,
    na.rm = FALSE,
    maxgap = 24 # 24 × 5min = 120min
  )
  
  # Step 4: Find interpolated points
  complete_data <- complete_data |>
    mutate(interpolated = is.na(glucose) & !is.na(glucose_interp))
  
  # Step 5: Assign segment ID based on valid interpolation segments
  complete_data <- complete_data |>
    mutate(valid_segment = !is.na(glucose_interp)) |>
    mutate(segment_id = {
      # Use data.table::rleid() to identify runs of valid segments
      segment_ids <- rep(NA_integer_, n())
      segment_ids[valid_segment] <- 
        data.table::rleid(valid_segment)[valid_segment]
      segment_ids
    }) |>
    select(time, glucose, glucose_interp, interpolated, segment_id)
}

## Check segment length
valid_seg_id <- function(data, min_length = 336, remove_front_length = 24) {
  tbl_id <- data |>
    group_by(id, segment_id) |>
    summarize(n = n(), .groups = "drop") |>
    drop_na(segment_id) |>
    filter(n >= min_length) |>
    select(id, segment_id)
  
  data_valid <- data |>
    inner_join(tbl_id, by = c("id", "segment_id")) |>
    select(id, segment_id, time, glucose, glucose_interp, interpolated) |>
    arrange(id, segment_id, time) |>
    group_by(id, segment_id) |>
    slice(-(1:remove_front_length)) |>
    ungroup()
  
  
  # Re-identify segments
  data_valid <- data_valid |>
    group_by(id, segment_id) |>
    mutate(first_time = min(time)) |>
    ungroup() |>
    arrange(id, first_time) |>
    group_by(id) |>
    mutate(segment_id = dense_rank(first_time)) |>
    select(-first_time) |>
    ungroup()
  
  return(data_valid)
}

## Get how long each segment is
get_seg_length <- function(data, min_length = 336, remove_front_length = 24) {
  min_length <- min_length - remove_front_length
  data |>
    group_by(id, segment_id) |>
    summarize(n = n(), .groups = "drop") |>
    arrange(desc(n)) |>
    mutate(min_length_times = n %/% min_length) |>
    select(id, segment_id, n, min_length_times) |>
    select(id, segment_id, min_length_times) |>
    arrange(id, segment_id) |>
    group_by(id) |>
    mutate(cumulative_time = cumsum(min_length_times),
           start_time = cumulative_time - min_length_times + 1) |>
    ungroup()
}

## Remove patients with less than 3 segments
patient_filter <- function(data, seg_sum){
  valid_id <- seg_sum |>
    group_by(id) |>
    summarize(n_sum = sum(min_length_times), .groups = "drop") |>
    filter(n_sum >= 3) |>
    pull(id)
  
  valid_data <- data |>
    filter(id %in% valid_id)
  
  invalid_data <- data |>
    filter(!(id %in% valid_id)) |>
    mutate(set = "train",
           glucose_interp = as.integer(round(glucose_interp)))
  
  return(list(valid_data = valid_data, invalid_data = invalid_data))
}

## Get how many segment we assign to each set
assign_split_counts <- function(N) {
  train <- ceiling(N * 0.5)
  remaining <- N - train
  val <- ceiling(remaining * 0.5)
  test <- N - train - val
  
  return(c(train = train, val = val, test = test))
}

## Get Split time
get_split_time <- function(data, seg_sum, min_length = 336,
                           remove_front_length = 24) {
  min_length <- min_length - remove_front_length
  
  split_time <- tibble(
    id = data |> pull(id) |> unique(),
    train_end_seg = NA,
    train_end_time = NA,
    train_endseg_flag = 0,
    val_end_seg = NA,
    val_end_time = NA,
    val_endseg_flag = 0
  )
  
  # Compute the total number of vectors in each patient
  total_n <- seg_sum |>
    group_by(id) |>
    summarize(N = max(cumulative_time), .groups = "drop") |>
    arrange(id) |>
    pull(N)
  
  for (i in seq_len(nrow(split_time))) {
    select_id <- split_time$id[i]
    # Get how many vector in training/validation/testing set
    data_split <- assign_split_counts(total_n[i])
    
    train_split <- seg_sum |>
      filter(id == select_id,
             data_split[1] >= start_time,
             data_split[1] <= cumulative_time) |>
      mutate(index_in_segment = data_split[1] - start_time + 1,
             flag = ifelse(index_in_segment == min_length_times, 1, 0)) |>
      select(segment_id, index_in_segment, flag)
    
    valid_split <- seg_sum |>
      filter(id == select_id,
             data_split[1] + data_split[2] >= start_time,
             data_split[1] + data_split[2] <= cumulative_time) |>
      mutate(index_in_segment = data_split[1] + data_split[2] - 
               start_time + 1,
             flag = ifelse(index_in_segment == min_length_times, 1, 0)) |>
      select(segment_id, index_in_segment, flag)
    
    split_time$train_end_seg[i] <- train_split$segment_id[1]
    split_time$train_end_time[i] <- train_split$index_in_segment[1]
    split_time$val_end_seg[i] <- valid_split$segment_id[1]
    split_time$val_end_time[i] <- valid_split$index_in_segment[1]
    split_time$train_endseg_flag[i] <- train_split$flag[1]
    split_time$val_endseg_flag[i] <- valid_split$flag[1]
  }
  
  data["set"] <- NA
  
  data <- data |>
    left_join(split_time, by = "id") |>
    mutate(
      set = case_when(
        val_endseg_flag == 1 & segment_id <= val_end_seg ~ "valid",
        val_endseg_flag == 0 & segment_id < val_end_seg ~ "valid",
        TRUE ~ "test"
      )
    ) |>
    group_by(id, segment_id) |>
    mutate(row_number_within_segment = row_number()) |>
    group_by(id) |>
    mutate(
      set = case_when(
        val_endseg_flag == 0 & segment_id == val_end_seg &
          row_number_within_segment <= val_end_time * min_length ~ "valid",
        TRUE ~ set
      )
    ) |>
    select(-row_number_within_segment) |>
    ungroup()
  
  data <- data |>
    mutate(
      set = case_when(
        train_endseg_flag == 1 & segment_id <= train_end_seg ~ "train",
        train_endseg_flag == 0 & segment_id < train_end_seg ~ "train",
        TRUE ~ set
      )
    ) |>
    group_by(id, segment_id) |>
    mutate(row_number_within_segment = row_number()) |>
    group_by(id) |>
    mutate(
      set = case_when(
        train_endseg_flag == 0 & segment_id == train_end_seg &
          row_number_within_segment <= train_end_time * min_length ~ "train",
        TRUE ~ set
      )
    ) |>
    select(id, segment_id, time, glucose, glucose_interp, interpolated, set)
  
  return(data)
}

## Anderson
Anderson_result <- anderson |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Anderson_result <- valid_seg_id(Anderson_result, min_length = 336,
                                remove_front_length = 24)

Anderson_seg <- get_seg_length(Anderson_result, min_length = 336,
                               remove_front_length = 24)

Anderson_result_list <- patient_filter(Anderson_result, Anderson_seg)

Anderson_result <- Anderson_result_list$valid_data
Anderson_invalid <- Anderson_result_list$invalid_data

Anderson_seg <- get_seg_length(Anderson_result, min_length = 336,
                               remove_front_length = 24)

Anderson_result <- get_split_time(Anderson_result, Anderson_seg)

Anderson_result <- Anderson_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Anderson_invalid) |>
  arrange(id, segment_id, time)

rm(anderson, Anderson_seg,
   Anderson_result_list, Anderson_invalid)

## Broll

Broll_result <- broll |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Broll_result <- valid_seg_id(Broll_result, min_length = 336,
                             remove_front_length = 24)

Broll_seg <- get_seg_length(Broll_result, min_length = 336,
                            remove_front_length = 24)

Broll_result_list <- patient_filter(Broll_result, Broll_seg)

Broll_result <- Broll_result_list$valid_data
Broll_invalid <- Broll_result_list$invalid_data

Broll_seg <- get_seg_length(Broll_result, min_length = 336,
                            remove_front_length = 24)

Broll_result <- get_split_time(Broll_result, Broll_seg)

Broll_result <- Broll_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Broll_invalid) |>
  arrange(id, segment_id, time)

rm(broll, Broll_seg, Broll_result_list, Broll_invalid)

## Brown
Brown_result <- brown |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Brown_result <- valid_seg_id(Brown_result, min_length = 336,
                             remove_front_length = 24)

Brown_seg <- get_seg_length(Brown_result, min_length = 336,
                            remove_front_length = 24)

Brown_result_list <- patient_filter(Brown_result, Brown_seg)

Brown_result <- Brown_result_list$valid_data
Brown_invalid <- Brown_result_list$invalid_data

Brown_seg <- get_seg_length(Brown_result, min_length = 336,
                            remove_front_length = 24)

Brown_result <- get_split_time(Brown_result, Brown_seg)

Brown_result <- Brown_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Brown_invalid) |>
  arrange(id, segment_id, time)

rm(brown, Brown_seg, Brown_result_list, Brown_invalid)

## cgmacros
CGMacros_result <- cgmacros |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

CGMacros_result <- valid_seg_id(CGMacros_result, min_length = 336,
                                remove_front_length = 24)

CGMacros_seg <- get_seg_length(CGMacros_result, min_length = 336,
                               remove_front_length = 24)

CGMacros_result_list <- patient_filter(CGMacros_result, CGMacros_seg)

CGMacros_result <- CGMacros_result_list$valid_data
CGMacros_invalid <- CGMacros_result_list$invalid_data

CGMacros_seg <- get_seg_length(CGMacros_result, min_length = 336,
                               remove_front_length = 24)

CGMacros_result <- get_split_time(CGMacros_result, CGMacros_seg)

CGMacros_result <- CGMacros_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(CGMacros_invalid) |>
  arrange(id, segment_id, time)

rm(cgmacros, CGMacros_seg,
   CGMacros_result_list, CGMacros_invalid)

## Colas
Colas_result <- colas |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Colas_result <- valid_seg_id(Colas_result, min_length = 336,
                             remove_front_length = 24)

Colas_seg <- get_seg_length(Colas_result, min_length = 336,
                            remove_front_length = 24)

Colas_result <- Colas_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp)))

Colas_result["set"] <- "train"

rm(colas, Colas_seg)

## Hall
Hall_result <- hall |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Hall_result <- valid_seg_id(Hall_result, min_length = 336,
                            remove_front_length = 24)

Hall_seg <- get_seg_length(Hall_result, min_length = 336,
                           remove_front_length = 24)

Hall_result_list <- patient_filter(Hall_result, Hall_seg)

Hall_result <- Hall_result_list$valid_data
Hall_invalid <- Hall_result_list$invalid_data

Hall_seg <- get_seg_length(Hall_result, min_length = 336,
                           remove_front_length = 24)

Hall_result <- get_split_time(Hall_result, Hall_seg)
Hall_result <- Hall_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Hall_invalid) |>
  arrange(id, segment_id, time)

rm(hall, Hall_seg, Hall_result_list, Hall_invalid)

## Lynch
Lynch_result <- lynch |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Lynch_result <- valid_seg_id(Lynch_result, min_length = 336,
                             remove_front_length = 24)

Lynch_seg <- get_seg_length(Lynch_result, min_length = 336,
                            remove_front_length = 24)

Lynch_result_list <- patient_filter(Lynch_result, Lynch_seg)

Lynch_result <- Lynch_result_list$valid_data
Lynch_invalid <- Lynch_result_list$invalid_data

Lynch_seg <- get_seg_length(Lynch_result, min_length = 336,
                            remove_front_length = 24)

Lynch_result <- get_split_time(Lynch_result, Lynch_seg)
Lynch_result <- Lynch_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Lynch_invalid) |>
  arrange(id, segment_id, time)

rm(lynch, Lynch_seg, Lynch_result_list, Lynch_invalid)

## Shah
Shah_result <- shah |>
  group_by(id) |>
  mutate(time = as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")) |>
  group_modify(~ linear_interpolation(.x,
                                      Timestamp = "time",
                                      Glucose = "gl")) |>
  ungroup()

Shah_result <- valid_seg_id(Shah_result, min_length = 336,
                            remove_front_length = 24)

Shah_seg <- get_seg_length(Shah_result, min_length = 336,
                           remove_front_length = 24)

Shah_result_list <- patient_filter(Shah_result, Shah_seg)

Shah_result <- Shah_result_list$valid_data
Shah_invalid <- Shah_result_list$invalid_data

Shah_seg <- get_seg_length(Shah_result, min_length = 336,
                           remove_front_length = 24)

Shah_result <- get_split_time(Shah_result, Shah_seg)

Shah_result <- Shah_result |>
  mutate(glucose_interp = as.integer(round(glucose_interp))) |>
  rbind(Shah_invalid) |>
  arrange(id, segment_id, time)

rm(shah, Shah_seg, Shah_result_list, Shah_invalid)

### Merge all data into a single file
transform_data <- function(data, demo, dataset_name, test.prop = 0.2){
  set.seed(1017)
  return.data <- data |>
    select(PtID = id,
           SID = segment_id,
           time,
           glucose = glucose_interp,
           if_interpolated = interpolated,
           set) |>
    mutate(dataset = dataset_name)
  
  PtID.list <- return.data$PtID |> unique() |> sort()
  n_external_test <- ceiling(length(PtID.list) * test.prop)
  sampled_PtIDs <- sample(PtID.list, n_external_test)
  
  return.data <- return.data |>
    mutate(set = ifelse(PtID %in% sampled_PtIDs, "exter_test", set))
  
  return.demo <- demo |>
    filter(PtID %in% PtID.list) |>
    mutate(dataset = dataset_name,
           set = ifelse(PtID %in% sampled_PtIDs, "exter_test", "train"))
  
  return(list(data = return.data, demo = return.demo))
}

data.all <- tibble()
demo.all <- tibble()
dataset_name.list <- c("Anderson", "Broll", "Brown", "CGMacros",
                       "Colas", "Hall", "Lynch", "Shah")
num.dataset <- length(dataset_name.list)
ts.files <- paste0(dataset_name.list, "_result")
demo.files <- paste0(tolower(dataset_name.list), "_demo")

for(i in 1:num.dataset){
  data <- get(ts.files[i])
  demo <- get(demo.files[i])
  processed.data <- transform_data(data, demo, dataset_name.list[i])
  
  data.all <- bind_rows(data.all, processed.data$data)
  demo.all <- bind_rows(demo.all, processed.data$demo)
}

data.all <- data.all |>
  group_by(PtID, SID, dataset) |>
  mutate(UID = cur_group_id()) |>
  ungroup()

write_parquet(data.all, paste0(cleaned_folder, "/merged_5min.parquet"))

demo.processed <- demo.all |>
  mutate(Race = ifelse(Ethnicity %in% c("Black, African American",
                                        "African American", "White"),
                       Ethnicity, Race),
         Ethnicity = case_when(
           Ethnicity %in% c("Black, African American", 
                            "African American",
                            "White") ~ "Nonhispanic",
           Ethnicity %in% c("Hispanic or Latino",
                            "Hispanic/Latino") ~ "Hispanic",
           Ethnicity == "Not Hispanic or Latino" ~ "Nonhispanic",
           TRUE ~ NA
         ),
         Race = case_when(
           str_detect(Race, regex("White", ignore_case = TRUE)) ~ "White",
           str_detect(Race, regex("Black|African American",
                                  ignore_case = TRUE)) ~ "Black",
           Race %in% c("Unknown/not reported", NA) ~ NA_character_,
           TRUE ~ "Other"
         ))

demo.processed <- demo.processed |>
  mutate(
    BMI = ifelse(!is.na(Height) & !is.na(Weight),
                 Weight / (Height/100)^2,
                 BMI)
  )

write_csv(demo.processed, paste0(cleaned_folder, "/merged_demo.csv"))
