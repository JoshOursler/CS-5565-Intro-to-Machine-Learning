### Regression
medical <- read.csv('insurance.csv')

# Testing and training split
set.seed(9879)
sample_size <- floor(0.7 * nrow(medical))
train_indices <- sample(seq_len(nrow(medical)), size=sample_size)

medical_train <- medical[train_indices, ]
medical_test <- medical[-train_indices, ]

# Linear Regression
attach(medical_train)
medical.lm.fit <- lm(charges ~ bmi)
plot(bmi, charges)
abline(medical.lm.fit, lwd=3, col='red')
summary(medical.lm.fit)

# Polynomial Regression
attach(medical_train)
medical.lm.fit2 <- lm(charges ~ poly(bmi, 5))
plot(bmi, charges)
ix <- sort(bmi, index.return=T)$ix
pred <- predict(medical.lm.fit2)
lines(bmi[ix], pred[ix], lwd=3, col='red')
summary(medical.lm.fit2)

# Multi-Linear Regression
attach(medical_train)
medical.lm.fit3 <- lm(charges ~ age + bmi + smoker + children + region)
summary(medical.lm.fit3)

### Feature Selection
bank <- read.csv('bank.csv', stringsAsFactors = TRUE)

# Forward Selection
library(leaps)
regfit.fwd <- regsubsets(loan ~ ., data = bank, method = 'forward')
fwd.summary <- summary(regfit.fwd)
plot(fwd.summary$rss, xlab = 'Number of Variables', ylab = 'RSS')
plot(fwd.summary$adjr2, xlab = 'Number of Variables', ylab = 'Adjusted RSq')

# Backward Selection
regfit.bkwd <- regsubsets(loan ~ ., data = bank, method = 'backward')
bkwd.summary <- summary(regfit.bkwd)
plot(bkwd.summary$rss, xlab = 'Number of Variables', ylab = 'RSS')
plot(bkwd.summary$adjr2, xlab = 'Number of Variables', ylab = 'Adjusted RSq')

# PCR
library(ggfortify)
library(ggplot2)
library(patchwork)
bank.pca <- model.matrix(loan ~ . -1, data = bank)
pca_result <- prcomp(bank.pca, center = TRUE, scale. = TRUE)
summary(pca_result)
# Plots
pca_plot <- function(i, j) {
  autoplot(pca_result, data = bank, colour = 'loan', x = i, y = j, alpha = 0.6) + 
    labs(title = paste0('PC', i, ' vs PC', j)) +
    theme_minimal() +
    theme(legend.position = 'bottom')
}
plots <- list(
  pca_plot(1,2), pca_plot(1,3), pca_plot(1,4),
  pca_plot(2,3), pca_plot(2,4), pca_plot(3,4)
)
wrap_plots(plots, ncol = 3) + plot_annotation(
  title = 'PCA Pairwise Plots (PC1-PC4)',
  subtitle = 'Colored by Loan'
)

### Classification
mushrooms <- read.csv('mushrooms.csv', stringsAsFactors = TRUE)

m.clean <- mushrooms
const <- sapply(m.clean, function(x) length(unique(x)) < 2)
m.clean <- m.clean[, !const]

# Training/Testing Split
set.seed(9879)
sample_size <- floor(0.5 * nrow(m.clean))
train_indices <- sample(seq_len(nrow(m.clean)), size=sample_size)

m.clean_train <- m.clean[train_indices, ]
m.clean_test <- m.clean[-train_indices, ]

# Logistic Regression
mushrooms.logit <- glm(class ~ ., data = m.clean_train, family = binomial)

logit.pred <- predict(mushrooms.logit, newdata = m.clean_test, type = 'response')

test_pred <- ifelse(logit.pred > 0.5, levels(m.clean$class)[2], levels(m.clean$class)[1])
table(Predicted = test_pred, Actual = m.clean_test$class)

library(pROC)
roc_obj <- roc(m.clean_test$class, logit.pred)
plot(roc_obj, col = 'darkgreen', lwd = 2, main = 'ROC Curve – Logistic Regression')

# Linear Discriminant Analysis
library(MASS)
mushrooms.lda <- lda(class ~ ., data = m.clean_train)

lda.pred <- predict(mushrooms.lda, newdata = m.clean_test)

table(Predicted = lda.pred$class, Actual = lda.pred$class)

plot(predict(mushrooms.lda)$x[,1], col = m.clean_test$class, pch = 19, xlab = 'LD1', ylab = '', main = 'LDA of Testing Data')
legend('topright', legend = levels(m.clean$class), col = 1:2, pch = 19)